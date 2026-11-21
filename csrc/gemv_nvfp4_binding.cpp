#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <limits>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace quanta_decode {

// Forward declarations of CUDA launchers
void launch_nvfp4_gemv_fp32(
    const uint8_t* W_packed,
    const uint8_t* S_block,
    const float* X,
    float* Y,
    int M,
    int N,
    int K,
    float s_global,
    cudaStream_t stream
);

void launch_nvfp4_gemv_fp16(
    const uint8_t* W_packed,
    const uint8_t* S_block,
    const half* X,
    half* Y,
    int M,
    int N,
    int K,
    float s_global,
    cudaStream_t stream
);

torch::Tensor nvfp4_gemv_forward(
    torch::Tensor W_packed,
    torch::Tensor S_block,
    torch::Tensor X,
    double s_global
) {
    TORCH_CHECK(W_packed.is_cuda(), "W_packed must be a CUDA tensor");
    TORCH_CHECK(S_block.is_cuda(), "S_block must be a CUDA tensor");
    TORCH_CHECK(X.is_cuda(), "X must be a CUDA tensor");
    TORCH_CHECK(W_packed.device() == X.device() && S_block.device() == X.device(),
                "All tensors must reside on the same CUDA device");
    c10::cuda::CUDAGuard guard(X.device());
    TORCH_CHECK(W_packed.scalar_type() == at::kByte && S_block.scalar_type() == at::kByte,
                "Pass packed weights and scale bytes as uint8");
    TORCH_CHECK(W_packed.is_contiguous() && S_block.is_contiguous() && X.is_contiguous(),
                "The native kernel requires contiguous tensors");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(W_packed.data_ptr()) % alignof(uint32_t) == 0,
                "The packed payload must be uint32-aligned");

    TORCH_CHECK(W_packed.dim() == 2, "W_packed must be 2D [N, K / 2]");
    TORCH_CHECK(S_block.dim() == 2, "S_block must be 2D [N, K / 16]");
    TORCH_CHECK(X.dim() == 2, "X must be 2D [M, K]");

    TORCH_CHECK(X.size(0) >= 1 && X.size(0) <= 8, "Expected 1 to 8 activation rows");
    TORCH_CHECK(W_packed.size(0) > 0 && W_packed.size(1) > 0 && W_packed.size(1) % 8 == 0,
                "Expected nonempty rows of complete NVFP4 blocks");
    TORCH_CHECK(W_packed.size(1) <= (std::numeric_limits<int>::max() - 512) / 2 &&
                W_packed.size(0) <= std::numeric_limits<int>::max() / X.size(0) - 4,
                "Shape exceeds native kernel index range");
    int N = W_packed.size(0);
    int K_half = W_packed.size(1);
    int K = K_half * 2;
    int M = X.size(0);

    TORCH_CHECK(X.size(1) == K, "X inner dimension must match weight K");
    TORCH_CHECK(S_block.size(0) == N, "S_block rows must match N");
    TORCH_CHECK(S_block.size(1) == K / 16, "S_block cols must be K / 16");

    auto options = torch::TensorOptions().dtype(X.dtype()).device(X.device());
    auto Y = torch::empty({M, N}, options);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

    const uint8_t* w_ptr = reinterpret_cast<const uint8_t*>(W_packed.data_ptr());
    const uint8_t* s_ptr = reinterpret_cast<const uint8_t*>(S_block.data_ptr());

    if (X.dtype() == torch::kFloat32) {
        launch_nvfp4_gemv_fp32(
            w_ptr,
            s_ptr,
            X.data_ptr<float>(),
            Y.data_ptr<float>(),
            M, N, K,
            static_cast<float>(s_global),
            stream
        );
    } else if (X.dtype() == torch::kFloat16) {
        launch_nvfp4_gemv_fp16(
            w_ptr,
            s_ptr,
            reinterpret_cast<const half*>(X.data_ptr<at::Half>()),
            reinterpret_cast<half*>(Y.data_ptr<at::Half>()),
            M, N, K,
            static_cast<float>(s_global),
            stream
        );
    } else {
        TORCH_CHECK(false, "Unsupported activation dtype: only float32 and float16 are supported.");
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return Y;
}

} // namespace quanta_decode

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "nvfp4_gemv_forward",
        &quanta_decode::nvfp4_gemv_forward,
        "Quanta-Decode Small-M CUDA-Core NVFP4 GEMV forward pass (M in [1, 8])"
    );
}

