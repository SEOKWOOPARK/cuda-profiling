from numpy import arange, dot, float32, zeros
from numpy.testing import assert_allclose

# Small CPU example: A is (M, K), B is (K, N), and C is (M, N).
M, N, K = 4, 4, 4
BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K = 2, 2, 2

A = arange(1, M * K + 1, dtype=float32).reshape(M, K)
B = arange(1, K * N + 1, dtype=float32).reshape(K, N)
C = zeros((M, N), dtype=float32)

# Output tiles are independent; these Python loops run sequentially.
for m in range(0, M, BLOCK_SIZE_M):
    for n in range(0, N, BLOCK_SIZE_N):
        rows = min(BLOCK_SIZE_M, M - m)
        cols = min(BLOCK_SIZE_N, N - n)
        acc = zeros((rows, cols), dtype=float32)

        for k in range(0, K, BLOCK_SIZE_K):
            a = A[m : m + BLOCK_SIZE_M, k : k + BLOCK_SIZE_K]
            b = B[k : k + BLOCK_SIZE_K, n : n + BLOCK_SIZE_N]
            acc += dot(a, b)
        C[m : m + BLOCK_SIZE_M, n : n + BLOCK_SIZE_N] = acc


print("A:\n", A)
print("B:\n", B)
print("C (blocked matrix multiplication):\n", C)

assert_allclose(C, A @ B, rtol=1e-5, atol=1e-5)
print("PASS: C matches NumPy A @ B")


# ----------------------------------------------------------------
# Triton GEMM: load tiles, multiply and accumulate over K, then store C.
# The 2x2 blocks above are for the NumPy example; tl.dot uses larger GPU tiles.
# https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html
# Masks let these larger tiles also handle the small 4x4 input safely.
import torch
import triton
import triton.language as tl


# Autotuning compares tile sizes, warp counts, and pipeline stage counts.
# GROUP_SIZE_M=1 is a baseline; larger groups encourage reuse in the L2 cache.
GEMM_CONFIGS = [
    triton.Config(
        {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 16, "BLOCK_SIZE_K": 16, "GROUP_SIZE_M": 1},
        num_warps=4, num_stages=2,
    ),
    triton.Config(
        {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 4},
        num_warps=4, num_stages=2,
    ),
    triton.Config(
        {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 4},
        num_warps=4, num_stages=3,
    ),
    triton.Config(
        {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 4},
        num_warps=8, num_stages=3,
    ),
]


@triton.autotune(
    configs=GEMM_CONFIGS,
    key=["M", "N", "K", "stride_am", "stride_ak", "stride_bk", "stride_bn"],
)
@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    # 1. Each program owns one C tile and computes its entire K reduction.
    # Group nearby tile rows to encourage A/B reuse in L2. This does not
    # impose an execution order on the GPU programs.
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_in_group = pid % num_pid_in_group
    pid_m = first_pid_m + pid_in_group % group_size_m
    pid_n = pid_in_group // group_size_m

    # 2. Select the rows of A and columns of B for this C tile.
    # local_k stays fixed; k below moves the starting position along K.
    offs_am = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    local_k = tl.arange(0, BLOCK_SIZE_K)
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    # 3. Load, multiply, and accumulate every pair of A/B tiles along K.
    # This loop now runs inside the GPU program, rather than in Python.
    for k in range(0, K, BLOCK_SIZE_K):
        offs_k = k + local_k
        a_ptrs = a_ptr + offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn

        # Mask every dimension so partial M, N, and K tiles are safe.
        # Missing values are zero, so they do not change the matrix product.
        a = tl.load(
            a_ptrs,
            mask=(offs_am[:, None] < M) & (offs_k[None, :] < K),
            other=0.0,
        )
        b = tl.load(
            b_ptrs,
            mask=(offs_k[:, None] < K) & (offs_bn[None, :] < N),
            other=0.0,
        )

        # Compute accumulator += a @ b. IEEE avoids TF32 truncation for
        # FP32 inputs; FP16 inputs can use Tensor Cores with FP32 accumulation.
        accumulator = tl.dot(a, b, accumulator, input_precision="ieee")

    # 4. Store the completed C tile in the output matrix.
    c_ptrs = c_ptr + offs_am[:, None] * stride_cm + offs_bn[None, :] * stride_cn
    c_mask = (offs_am[:, None] < M) & (offs_bn[None, :] < N)
    c = accumulator.to(c_ptr.dtype.element_ty)
    tl.store(c_ptrs, c, mask=c_mask)

def grid(meta):
    num_tiles_m = triton.cdiv(m, meta["BLOCK_SIZE_M"])
    num_tiles_n = triton.cdiv(n, meta["BLOCK_SIZE_N"])

    return (num_tiles_m * num_tiles_n)


def matmul(a, b):
    """Multiply nonempty 2D CUDA tensors with matching FP16 or FP32 dtypes."""
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("A and B must be two-dimensional matrices")
    if not a.is_cuda or not b.is_cuda or a.device != b.device:
        raise ValueError("A and B must be on the same CUDA device")
    if a.dtype != b.dtype or a.dtype not in (torch.float16, torch.float32):
        raise ValueError("A and B must have the same dtype: float16 or float32")
    m, k = a.shape
    b_k, n = b.shape
    if k != b_k:
        raise ValueError("The number of A columns must equal the number of B rows")
    if min(m, n, k) == 0:
        raise ValueError("M, N, and K must all be positive")

    c = torch.empty((m, n), device=a.device, dtype=a.dtype)
    # Autotuning can change tile sizes, so compute the grid for each candidate.
    grid = lambda meta: (
        triton.cdiv(m, meta["BLOCK_SIZE_M"]) * triton.cdiv(n, meta["BLOCK_SIZE_N"]),
    )

    with torch.cuda.device(a.device):
        matmul_kernel[grid](
            a, b, c,
            m, n, k,
            a.stride(0), a.stride(1),
            b.stride(0), b.stride(1),
            c.stride(0), c.stride(1),
        )
    return c


def check_matmul(label, a, b):
    """Check GPU GEMM against NumPy, including the input tensors' strides."""
    actual = matmul(a, b)
    expected = a.float().cpu().numpy() @ b.float().cpu().numpy()
    tolerance = 1e-2 if a.dtype == torch.float16 else 1e-4
    assert_allclose(actual.float().cpu().numpy(), expected, rtol=tolerance, atol=tolerance)
    print(f"PASS: {label}, A={tuple(a.shape)}, B={tuple(b.shape)}, dtype={a.dtype}")
    print("Selected configuration:", matmul_kernel.best_config)
    return actual


if __name__ == "__main__":
    if torch.cuda.is_available():
        print("\nTriton GEMM on", torch.cuda.get_device_name())
        # Reuse the original 4x4 arrays and compare with the blocked NumPy C.
        A_gpu = torch.from_numpy(A).to("cuda")
        B_gpu = torch.from_numpy(B).to("cuda")
        C_gpu = check_matmul("original 4x4 example", A_gpu, B_gpu)
        assert_allclose(C_gpu.cpu().numpy(), C, rtol=1e-5, atol=1e-5)
        print("C (Triton GEMM):\n", C_gpu.cpu().numpy())

        # These dimensions exercise multiple C tiles, multiple K iterations,
        # all three boundary masks, and a partial final group for the grouped configs.
        torch.manual_seed(0)
        m, n, k = 321, 131, 73
        check_matmul(
            "partial tiles and grouped programs",
            torch.randn((m, k), device="cuda"),
            torch.randn((k, n), device="cuda"),
        )
        check_matmul(
            "transposed inputs with noncontiguous strides",
            torch.randn((k, m), device="cuda").T,
            torch.randn((n, k), device="cuda").T,
        )
        check_matmul(
            "FP16 inputs with FP32 accumulation",
            torch.randn((33, 35), device="cuda", dtype=torch.float16),
            torch.randn((35, 65), device="cuda", dtype=torch.float16),
        )
    else:
        print("\nSKIP: Triton GEMM needs a CUDA GPU. The NumPy computation passed.")
