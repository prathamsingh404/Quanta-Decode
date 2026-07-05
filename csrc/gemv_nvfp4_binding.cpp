#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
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

    TORCH_CHECK(W_packed.dim() == 2, "W_packed must be 2D [N, K / 2]");
    TORCH_CHECK(S_block.dim() == 2, "S_block must be 2D [N, K / 16]");
    TORCH_CHECK(X.dim() == 2, "X must be 2D [M, K]");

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

