# Apply the Proton SIGFPE fix to a triton checkout (run from the repo root). Parts can be selected for
# ablation: python apply_fix.py native python test   (default: all three). Exact-match edits; asserts on drift.
import sys

parts = set(sys.argv[1:]) or {"native", "python", "test"}


def edit(path, old, new):
    s = open(path).read()
    assert s.count(old) == 1, f"{path}: anchor not found exactly once"
    open(path, "w").write(s.replace(old, new))
    print("patched", path)


if "native" in parts:
    p = "third_party/proton/csrc/lib/Profiler/Instrumentation/InstrumentationProfiler.cpp"
    edit(p, """  config->totalUnits = functionMetadata.at(functionId).getNumWarps();
  config->numBlocks = bufferSize / config->scratchMemSize;""",
         """  config->totalUnits = functionMetadata.at(functionId).getNumWarps();
  if (config->scratchMemSize == 0) {
    throw makeInvalidArgument("Function " + std::to_string(functionId) +
                              " has no profile scratch memory");
  }
  config->numBlocks = bufferSize / config->scratchMemSize;""")
    edit(p, """                                                 uint8_t *buffer, size_t size) {
  if (!buffer || !hostBuffer)
    return;
""", """                                                 uint8_t *buffer, size_t size) {
  if (!buffer || !hostBuffer)
    return;

  // Check the function before touching any profiler state. Kernels without
  // proton scopes have no profile scratch memory, so there is nothing to parse.
  auto metadataIt = functionMetadata.find(functionId);
  if (metadataIt == functionMetadata.end()) {
    throw makeRuntimeError("No instrumentation metadata for function " +
                           std::to_string(functionId));
  }
  if (metadataIt->second.getScratchMemorySize() == 0)
    return;
""")

if "python" in parts:
    p = "third_party/proton/proton/hooks/instrumentation.py"
    edit(p, """        libproton.exit_instrumented_op(stream, func, self._data_ptr(), alloc_size)

        if InstrumentationHook.enable_host_buffer:
            self._populate_host_buffer(func)
""", """        libproton.exit_instrumented_op(stream, func, self._data_ptr(), alloc_size)

        if InstrumentationHook.enable_host_buffer:
            self._populate_host_buffer(func)

        # The profiling allocator only runs for kernels with profile scratch memory.
        # Drop this launch's buffer so a later kernel without scopes does not see it.
        self.buffer = None
""")

if "test" in parts:
    p = "third_party/proton/test/test_instrumentation.py"
    edit(p, """@pytest.mark.parametrize("hook", ["triton", None])
def test_tree(device, tmp_path: pathlib.Path, hook):
""", '''@pytest.mark.parametrize("enable_host_buffer", [False, True])
def test_scoped_then_unscoped(device, tmp_path: pathlib.Path, enable_host_buffer):
    # A kernel without `pl.scope` launched after a scoped kernel in the same session
    # used to receive the scoped kernel's profiling buffer and crash with SIGFPE
    # (zero profile scratch size) in InstrumentationProfiler::getParserConfig.

    @triton.jit
    def scoped_kernel(x_ptr, BLOCK_SIZE: tl.constexpr):
        with pl.scope("scoped"):
            offsets = tl.arange(0, BLOCK_SIZE)
            tl.store(x_ptr + offsets, tl.load(x_ptr + offsets) + 1)

    @triton.jit
    def unscoped_kernel(x_ptr, BLOCK_SIZE: tl.constexpr):
        offsets = tl.arange(0, BLOCK_SIZE)
        tl.store(x_ptr + offsets, tl.load(x_ptr + offsets) + 2)

    x = torch.zeros(256, device=device)
    temp_file = tmp_path / "test_scoped_then_unscoped.chrome_trace"
    order = ["scoped", "unscoped", "unscoped", "scoped", "unscoped", "scoped"]
    proton.hooks.InstrumentationHook.enable_host_buffer = enable_host_buffer
    proton.start(str(temp_file.with_suffix("")), backend="instrumentation", data="trace")
    try:
        for kernel in order:
            if kernel == "scoped":
                scoped_kernel[(1, )](x, BLOCK_SIZE=256, num_warps=1)
            else:
                unscoped_kernel[(1, )](x, BLOCK_SIZE=256, num_warps=1)
                if enable_host_buffer:
                    # payload_size (header word 4) must not describe the previous kernel's buffer
                    header = proton.hooks.InstrumentationHook.host_buffer[:20].view(torch.int32)
                    assert header[4].item() == 0
    finally:
        proton.finalize()
        proton.hooks.InstrumentationHook.enable_host_buffer = False

    assert torch.all(x == 9)
    with open(temp_file, "rb") as f:
        events = json.load(f)["traceEvents"]
    scoped = [e for e in events if e.get("name") == "scoped"]
    assert len(scoped) == order.count("scoped")
    assert all(e["cat"] == "scoped_kernel" for e in scoped)
    assert not any(e.get("cat") == "unscoped_kernel" for e in events)


@pytest.mark.parametrize("hook", ["triton", None])
def test_tree(device, tmp_path: pathlib.Path, hook):
''')
