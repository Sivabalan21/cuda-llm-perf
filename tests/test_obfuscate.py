"""Step 13: the identifier obfuscator."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "harness"))
from llm import obfuscate as O  # noqa: E402
from llm import context as CX  # noqa: E402

SRC = r'''#include "bench_util.cuh"
#define TILE 16
// a comment naming sgemm
__global__ void sgemm_tiled(const float* A, float4* out, int width) {
  __shared__ float tileA[TILE];
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  float4 v = make_float4(1.f, 2.f, 3.f, 4.f);
  v.x = expf(A[row]) + std::sqrt(2.0f);
  out[row] = v;
  __syncthreads();
}
int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "sgemm_tiled", "matrix width for tiled sgemm");
  printf("tiled sgemm %d\n", a.n);
  sgemm_tiled<<<1, a.block>>>(nullptr, nullptr, 3);
}
'''


def test_renames_user_names_keeps_builtins():
    out, mapping = O.obfuscate(SRC, "sgemm_tiled")
    for name in ("sgemm_tiled", "tileA", "TILE", "width", "row"):
        assert name in mapping and not re.search(rf"\b{name}\b", out)
    for kept in ("blockIdx", "threadIdx", "__shared__", "__syncthreads", "make_float4", "float4", "expf", "std::sqrt",
                 "v.x", "bench::parse", "a.block", "a.n", "main", '#include "bench_util.cuh"'):
        assert kept in out, kept
    assert "sgemm" not in out.lower().replace("txt", "") and "tiled" not in out
    assert '"see the prompt"' in out and "%d" in out and "comment" not in out


def test_consistent_and_deterministic():
    a, m1 = O.obfuscate(SRC, "sgemm_tiled")
    b, m2 = O.obfuscate(SRC, "sgemm_tiled")
    assert a == b and m1 == m2
    k = m1["sgemm_tiled"]
    assert len(re.findall(rf"\b{k}\b", a)) == 2          # definition + launch


def test_generated_copies_hide_original_names():
    for name in O.NEUTRAL:
        d = O.OUT / name
        if not (d / "k.cu").exists():
            continue
        src = (d / "k.cu").read_text(encoding="utf-8")
        fn = CX.meta(name).get("kernel_function")
        assert name not in src
        if fn and len(fn) > 3:
            assert not re.search(rf"\b{re.escape(fn)}\b", src), (name, fn)


def test_obfuscated_context_uses_neutral_meaning():
    name = next((n for n in O.NEUTRAL if (O.OUT / n / "k.cu").exists()), None)
    if name is None:
        return
    ctx = CX.context(name, variant="obfuscated")
    assert ctx["n_meaning"] == O.NEUTRAL[name] and ctx["configs"] == CX.context(name)["configs"]
