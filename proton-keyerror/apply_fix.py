# Apply the Proton host-buffer KeyError fix to a Triton checkout (run from the repo root).
# Parts can be selected: python apply_fix.py fix test   (default: both). Exact-match edits; fails on drift.
import sys

parts = set(sys.argv[1:]) or {"fix", "test"}


def edit(path, old, new):
    s = open(path).read()
    assert s.count(old) == 1, f"{path}: anchor not found exactly once"
    open(path, "w").write(s.replace(old, new))
    print("patched", path)


if "fix" in parts:
    p = "third_party/proton/proton/hooks/instrumentation.py"
    edit(p, """    profile_buffer_size: int = 1
    profile_buffer_alignment: int = 128
""", """    profile_buffer_size: int = 1
    profile_buffer_alignment: int = 128
    # Metadata file of each loaded kernel, keyed by function handle. Shared by all hook instances: a kernel is
    # loaded (and `init_handle` called) only once, but it can be launched in later sessions. libproton keeps
    # its function metadata across sessions for the same reason.
    metadata_path: Dict[Any, Optional[str]] = {}
""")
    edit(p, """        self.buffer = None
        self.metadata_path: Dict[Any, Optional[str]] = {}
        self._instrumentation_backend""", """        self.buffer = None
        self._instrumentation_backend""")

if "test" in parts:
    p = "third_party/proton/test/test_instrumentation.py"
    edit(p, """def test_autotune(device, tmp_path: pathlib.Path):""",
         '''def test_host_buffer_kernel_from_earlier_session(device, tmp_path: pathlib.Path):
    # A kernel loaded during an earlier session is not loaded again, so `init_handle` is not called for it in
    # later sessions. Filling the host buffer for it in a later session used to raise KeyError.

    @triton.jit
    def foo(x_ptr, BLOCK_SIZE: tl.constexpr):
        with pl.scope("foo"):
            offsets = tl.arange(0, BLOCK_SIZE)
            tl.store(x_ptr + offsets, tl.load(x_ptr + offsets) + 1)

    x = torch.zeros(256, device=device)
    headers = []
    for session in range(2):
        temp_file = tmp_path / f"test_host_buffer_kernel_from_earlier_session_{session}.chrome_trace"
        proton.hooks.InstrumentationHook.enable_host_buffer = True
        proton.start(str(temp_file.with_suffix("")), backend="instrumentation", data="trace")
        try:
            foo[(1, )](x, BLOCK_SIZE=256, num_warps=1)
            headers.append(proton.hooks.InstrumentationHook.host_buffer[:20].clone())
        finally:
            proton.hooks.InstrumentationHook.enable_host_buffer = False
            proton.finalize()
        with temp_file.open() as f:
            events = json.load(f)["traceEvents"]
        # One warp, one scope: one event per session.
        assert [e["name"] for e in events if e.get("cat") == "foo"] == ["foo"]

    assert torch.all(x == 2)
    # Same kernel, same launch: the second session fills the same header (version, offsets, payload size).
    assert headers[0].view(torch.int32)[4] > 0
    assert torch.equal(headers[0], headers[1])


def test_autotune(device, tmp_path: pathlib.Path):''')
