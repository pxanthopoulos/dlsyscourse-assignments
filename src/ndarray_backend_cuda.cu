#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <iostream>
#include <sstream>

namespace needle {
namespace cuda {

#define BASE_THREAD_NUM 256
#define BASE_THREAD_NUM_X 16
#define BASE_THREAD_NUM_Y 16

#define TILE 4
typedef float scalar_t;
const size_t ELEM_SIZE = sizeof(scalar_t);

struct CudaArray {
  CudaArray(const size_t size) {
    cudaError_t err = cudaMalloc(&ptr, size * ELEM_SIZE);
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    this->size = size;
  }
  ~CudaArray() { cudaFree(ptr); }
  size_t ptr_as_int() { return (size_t)ptr; }
  
  scalar_t* ptr;
  size_t size;
};

struct CudaDims {
  dim3 block, grid;
};

CudaDims CudaOneDim(size_t size) {
  /**
   * Utility function to get cuda dimensions for 1D call
   */
  CudaDims dim;
  size_t num_blocks = (size + BASE_THREAD_NUM - 1) / BASE_THREAD_NUM;
  dim.block = dim3(BASE_THREAD_NUM, 1, 1);
  dim.grid = dim3(num_blocks, 1, 1);
  return dim;
}

#define MAX_VEC_SIZE 8
struct CudaVec {
  uint32_t size;
  int32_t data[MAX_VEC_SIZE];
};

CudaVec VecToCuda(const std::vector<int32_t>& x) {
  CudaVec shape;
  if (x.size() > MAX_VEC_SIZE) throw std::runtime_error("Exceeded CUDA supported max dimesions");
  shape.size = x.size();
  for (size_t i = 0; i < x.size(); i++) {
    shape.data[i] = x[i];
  }
  return shape;
}

////////////////////////////////////////////////////////////////////////////////
// Fill call
////////////////////////////////////////////////////////////////////////////////

__global__ void FillKernel(scalar_t* out, scalar_t val, size_t size) {
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[gid] = val;
}

void Fill(CudaArray* out, scalar_t val) {
  CudaDims dim = CudaOneDim(out->size);
  FillKernel<<<dim.grid, dim.block>>>(out->ptr, val, out->size);
}

////////////////////////////////////////////////////////////////////////////////
// Compact and setitem cals
////////////////////////////////////////////////////////////////////////////////

// Untility function to convert contiguous index i to memory location from strides

__device__ size_t IndexToOffset(size_t index, CudaVec shape, CudaVec strides) {
  size_t offset = 0;
  for (int32_t i = shape.size -1; i >= 0; i--) {
    offset += (index % shape.data[i]) * strides.data[i];
    index /= shape.data[i];
  }
  return offset;
}

__global__ void CompactKernel(const scalar_t* a, scalar_t* out, size_t size, CudaVec shape,
                              CudaVec strides, size_t offset) {
  /**
   * The CUDA kernel for the compact opeation.  This should effectively map a single entry in the 
   * non-compact input a, to the corresponding item (at location gid) in the compact array out.
   * 
   * Args:
   *   a: CUDA pointer to a array
   *   out: CUDA point to out array
   *   size: size of out array
   *   shape: vector of shapes of a and out arrays (of type CudaVec, for past passing to CUDA kernel)
   *   strides: vector of strides of out array
   *   offset: offset of out array
   */
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;

  /// BEGIN SOLUTION
  if (gid < size) {
    size_t offset_a = IndexToOffset(gid, shape, strides) + offset;
    out[gid] = a[offset_a];
  }
  /// END SOLUTION
}

void Compact(const CudaArray& a, CudaArray* out, std::vector<int32_t> shape,
             std::vector<int32_t> strides, size_t offset) {
  /**
   * Compact an array in memory.  Unlike the C++ version, in CUDA this will primarily call the 
   * relevant CUDA kernel.  In this case, we illustrate how you should set this up (i.e., we give 
   * you the code for this fuction, and also the prototype for the CompactKernel() function).  For
   * the functions after this, however, you'll need to define these kernels as you see fit to 
   * execute the underlying function.
   * 
   * Args:
   *   a: non-compact represntation of the array, given as input
   *   out: compact version of the array to be written
   *   shape: shapes of each dimension for a and out
   *   strides: strides of the *a* array (not out, which has compact strides)
   *   offset: offset of the *a* array (not out, which has zero offset, being compact)
   */

  // Nothing needs to be added here
  CudaDims dim = CudaOneDim(out->size);
  CompactKernel<<<dim.grid, dim.block>>>(a.ptr, out->ptr, out->size, VecToCuda(shape),
                                         VecToCuda(strides), offset);
}

__global__ void EwiseSetitemKernel(const scalar_t* a, scalar_t* out, size_t size, CudaVec shape,
                                 CudaVec strides, size_t offset) {
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;

  if (gid < size) {
    size_t offset_out = IndexToOffset(gid, shape, strides) + offset;
    out[offset_out] = a[gid];
  }
}

void EwiseSetitem(const CudaArray& a, CudaArray* out, std::vector<int32_t> shape,
                  std::vector<int32_t> strides, size_t offset) {
  /**
   * Set items in a (non-compact) array using CUDA.  Yyou will most likely want to implement a
   * EwiseSetitemKernel() function, similar to those above, that will do the actual work.
   * 
   * Args:
   *   a: _compact_ array whose items will be written to out
   *   out: non-compact array whose items are to be written
   *   shape: shapes of each dimension for a and out
   *   strides: strides of the *out* array (not a, which has compact strides)
   *   offset: offset of the *out* array (not a, which has zero offset, being compact)
   */
  /// BEGIN SOLUTION
  CudaDims dim = CudaOneDim(a.size);
  EwiseSetitemKernel<<<dim.grid, dim.block>>>(a.ptr, out->ptr, a.size, VecToCuda(shape),
                                             VecToCuda(strides), offset);
  /// END SOLUTION
}

__global__ void ScalarSetitemKernel(size_t size, scalar_t val, CudaArray* out, CudaVec shape,
                                 CudaVec strides, size_t offset) {
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;

  if (gid < size) {
    size_t offset_out = IndexToOffset(gid, shape, strides) + offset;
    out->ptr[offset_out] = val;
  }
}

void ScalarSetitem(size_t size, scalar_t val, CudaArray* out, std::vector<int32_t> shape,
                   std::vector<int32_t> strides, size_t offset) {
  /**
   * Set items is a (non-compact) array
   * 
   * Args:
   *   size: number of elements to write in out array (note that this will note be the same as
   *         out.size, because out is a non-compact subset array);  it _will_ be the same as the 
   *         product of items in shape, but covenient to just pass it here.
   *   val: scalar value to write to
   *   out: non-compact array whose items are to be written
   *   shape: shapes of each dimension of out
   *   strides: strides of the out array
   *   offset: offset of the out array
   */
  /// BEGIN SOLUTION
  CudaDims dim = CudaOneDim(size);
  ScalarSetitemKernel<<<dim.grid, dim.block>>>(size, val, out, VecToCuda(shape),
                                               VecToCuda(strides), offset);
  /// END SOLUTION
}

////////////////////////////////////////////////////////////////////////////////
// Elementwise and scalar operations
////////////////////////////////////////////////////////////////////////////////


// Generic templated drivers: Op is a small functor struct with a __device__
// operator() (see AddOp etc. below). The compiler generates one specialized
// kernel per Op used, so this costs nothing at runtime vs. writing each
// kernel by hand.

template <typename Op>
__global__ void EwiseKernel(const scalar_t* a, const scalar_t* b, scalar_t* out, size_t size, Op op) {
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[gid] = op(a[gid], b[gid]);
}

template <typename Op>
void EwiseApply(const CudaArray& a, const CudaArray& b, CudaArray* out, Op op) {
  CudaDims dim = CudaOneDim(out->size);
  EwiseKernel<<<dim.grid, dim.block>>>(a.ptr, b.ptr, out->ptr, out->size, op);
}

template <typename Op>
__global__ void ScalarKernel(const scalar_t* a, scalar_t val, scalar_t* out, size_t size, Op op) {
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[gid] = op(a[gid], val);
}

template <typename Op>
void ScalarApply(const CudaArray& a, scalar_t val, CudaArray* out, Op op) {
  CudaDims dim = CudaOneDim(out->size);
  ScalarKernel<<<dim.grid, dim.block>>>(a.ptr, val, out->ptr, out->size, op);
}

struct AddOp {
  __device__ scalar_t operator()(scalar_t a, scalar_t b) const { return a + b; }
};

void EwiseAdd(const CudaArray& a, const CudaArray& b, CudaArray* out) {
  /**
   * Add together two CUDA arrays.
   * Args:
   *   a: Input array 'a' to be added
   *   b: Input array 'b' to be added
   *   out: Output array to store the result of 'a + b'
   */
  EwiseApply(a, b, out, AddOp());
}

void ScalarAdd(const CudaArray& a, scalar_t val, CudaArray* out) {
  /**
   * Add a scalar value to every element of a CUDA array.
   * Args:
   *   a: Input array 'a'
   *   val: Scalar value to be added
   *   out: Output array to store the result of 'a + val'
   */
  ScalarApply(a, val, out, AddOp());
}

/**
 * In the code the follows, use the above template to create analogous elementise
 * and and scalar operators for the following functions.  See the numpy backend for
 * examples of how they should work.
 *   - EwiseMul, ScalarMul
 *   - EwiseDiv, ScalarDiv
 *   - ScalarPower
 *   - EwiseMaximum, ScalarMaximum
 *   - EwiseEq, ScalarEq
 *   - EwiseGe, ScalarGe
 *   - EwiseLog
 *   - EwiseExp
 *   - EwiseTanh
 *
 * If you implement all these naively, there will be a lot of repeated code, so
 * you are welcome (but not required), to use macros or templates to define these
 * functions (however you want to do so, as long as the functions match the proper)
 * signatures above.
 */

template <typename Op>
__global__ void UnaryKernel(const scalar_t* a, scalar_t* out, size_t size, Op op) {
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[gid] = op(a[gid]);
}

template <typename Op>
void UnaryApply(const CudaArray& a, CudaArray* out, Op op) {
  CudaDims dim = CudaOneDim(out->size);
  UnaryKernel<<<dim.grid, dim.block>>>(a.ptr, out->ptr, out->size, op);
}

struct MulOp {
  __device__ scalar_t operator()(scalar_t a, scalar_t b) const { return a * b; }
};

struct DivOp {
  __device__ scalar_t operator()(scalar_t a, scalar_t b) const { return a / b; }
};

struct PowOp {
  __device__ scalar_t operator()(scalar_t a, scalar_t b) const { return pow(a, b); }
};

struct MaximumOp {
  __device__ scalar_t operator()(scalar_t a, scalar_t b) const { return max(a, b); }
};

struct EqOp {
  __device__ scalar_t operator()(scalar_t a, scalar_t b) const { return static_cast<scalar_t>(a == b); }
};

struct GeOp {
  __device__ scalar_t operator()(scalar_t a, scalar_t b) const { return static_cast<scalar_t>(a >= b); }
};

struct LogOp {
  __device__ scalar_t operator()(scalar_t a) const { return log(a); }
};

struct ExpOp {
  __device__ scalar_t operator()(scalar_t a) const { return exp(a); }
};

struct TanhOp {
  __device__ scalar_t operator()(scalar_t a) const { return tanh(a); }
};

void EwiseMul(const CudaArray& a, const CudaArray& b, CudaArray* out) {
  EwiseApply(a, b, out, MulOp());
}

void ScalarMul(const CudaArray& a, scalar_t val, CudaArray* out) {
  ScalarApply(a, val, out, MulOp());
}

void EwiseDiv(const CudaArray& a, const CudaArray& b, CudaArray* out) {
  EwiseApply(a, b, out, DivOp());
}

void ScalarDiv(const CudaArray& a, scalar_t val, CudaArray* out) {
  ScalarApply(a, val, out, DivOp());
}

void ScalarPower(const CudaArray& a, scalar_t val, CudaArray* out) {
  ScalarApply(a, val, out, PowOp());
}

void EwiseMaximum(const CudaArray& a, const CudaArray& b, CudaArray* out) {
  EwiseApply(a, b, out, MaximumOp());
}

void ScalarMaximum(const CudaArray& a, scalar_t val, CudaArray* out) {
  ScalarApply(a, val, out, MaximumOp());
}

void EwiseEq(const CudaArray& a, const CudaArray& b, CudaArray* out) {
  EwiseApply(a, b, out, EqOp());
}

void ScalarEq(const CudaArray& a, scalar_t val, CudaArray* out) {
  ScalarApply(a, val, out, EqOp());
}

void EwiseGe(const CudaArray& a, const CudaArray& b, CudaArray* out) {
  EwiseApply(a, b, out, GeOp());
}

void ScalarGe(const CudaArray& a, scalar_t val, CudaArray* out) {
  ScalarApply(a, val, out, GeOp());
}

void EwiseLog(const CudaArray& a, CudaArray* out) {
  UnaryApply(a, out, LogOp());
}

void EwiseExp(const CudaArray& a, CudaArray* out) {
  UnaryApply(a, out, ExpOp());
}

void EwiseTanh(const CudaArray& a, CudaArray* out) {
  UnaryApply(a, out, TanhOp());
}


////////////////////////////////////////////////////////////////////////////////
// Matmul
////////////////////////////////////////////////////////////////////////////////

// BASE_THREAD_NUM_X = BASE_THREAD_NUM_Y = 16 (256 threads/block) is kept
// fixed at 4 blocks/SM (1024/256) rather than swept along with RT/S: a
// bigger block owns a bigger ST_M/ST_P tile (better global->shared
// intensity) but leaves fewer blocks resident on the SM for the scheduler
// to switch to when one stalls. Now, with 1024 threads per SM, we have 256
// threads per block and thus 4 blocks per SM.

// Every hyperparameter below trades intensity against parallelism the same
// way. Register tile size RT: bigger RT extracts more MACs per value loaded
// (intensity = RT/2) but produces fewer, bigger tiles -- fewer threads/
// blocks launched, so a small problem can run out of tiles to fill the
// GPU's 14 SMs even though a big RT wins on a big one (measured: RT=15 beat
// RT=8 by ~1.7x at n=2048, but was slower than naive at 128x128). Once
// shared memory enters the picture, RT (via ST_M=BASE_THREAD_NUM*RT) also
// sets the block's global->shared intensity, the same tradeoff one level
// up -- and now RT and chunk depth S jointly compete for one 48KB/block
// budget (RT*(2S+1) <= 768 here), so a bigger RT leaves less room for S and
// vice versa. S itself doesn't change total traffic (it cancels out), but a
// smaller S means more chunks, more __syncthreads() pairs, and -- since
// this kernel doesn't double-buffer -- more dead time per chunk waiting on
// the fetch; whether that dead time actually costs anything depends on real
// stall latency and how many other resident blocks exist to hide it, which
// no register/shared-memory budget model can predict -- only benchmarking
// can.
//
// The fully general fix is a per-call model.
// Once, at compile time, measure regs(RT) via ptxas
// for every candidate RT (independent of S; a thread's cost is roughly
// RT*RT accumulators + 2*RT operand slots + ~40 fixed overhead, but the
// real number comes from the compiler, not that formula). From regs(RT) and
// the shared-memory cost bytes(RT,S), derive blocks_per_sm(RT,S) =
// min(MAX_THREADS_PER_SM/BASE_THREAD_NUM, REGS_PER_SM/(BASE_THREAD_NUM*
// regs(RT)), SHARED_MEM_PER_SM/bytes(RT,S)) -- the three ceilings (threads,
// registers, shared memory) capping how many BASE_THREAD_NUM-thread blocks
// can be resident on one SM at that cost. Then at every Matmul() call,
// given the actual (M, N, P), pick the largest-intensity (RT, S) pair,
// among those satisfying the register/shared-memory feasibility bounds,
// whose tile count ceil(M/ST_M)*ceil(P/ST_P) still launches at least
// K * 14 * blocks_per_sm(RT, S) blocks (14 SMs, K = target oversubscription
// so the scheduler has slack to hide stalls) -- i.e. don't pick tile sizes
// so large that the problem's own tile count falls short of what the GPU
// could run in parallel. Dispatch to whichever of several precompiled
// kernel instantiations matches. This model still can't predict two real
// effects, though: the S-driven barrier/dead-time tradeoff above, and
// regs(RT) being a step function rather than smooth -- a small RT increase
// can jump blocks_by_regs down a tier (e.g. RT=6->8 here: regs 62->96 drops
// blocks_by_regs from 4 to 2), so the largest-RT-that-clears-the-bar rule
// can pick a worse point than a smaller RT sitting just below such a cliff
// (measured at 1024x1024, K=4: the model's RT=8,S=32 pick got 16.14x, but
// RT=6,S=16 -- one occupancy tier fatter, half the barriers -- got 25.85x).
// A true JIT (the way torch.compile actually operates) would close both
// gaps by benchmarking a handful of candidate kernels against the real
// input at runtime and caching the winner, rather than trying to predict
// it from a closed-form budget.

#define RT_M 4
#define RT_P 4
#define S 16
#define ST_M (BASE_THREAD_NUM_Y * RT_M)
#define ST_P (BASE_THREAD_NUM_X * RT_P)
#define WARP_SIZE 32
#define WLX BASE_THREAD_NUM_X
#define WLY ((WARP_SIZE + WLX - 1) / WLX)
#define B_STRIDE_X WLX

__global__ void MatmulKernel(const scalar_t* a, const scalar_t* b, scalar_t* out,
                             uint32_t M, uint32_t N, uint32_t P) {
  __shared__ scalar_t sA[ST_M][S+1];
  __shared__ scalar_t sB[S][ST_P];
  scalar_t out_temp[RT_M][RT_P] = {{0.0}};
  scalar_t a_temp[RT_M], b_temp[RT_P];
  uint32_t tid = blockDim.x * threadIdx.y + threadIdx.x;
  uint32_t nthreads = blockDim.x * blockDim.y;
  uint32_t local_row = threadIdx.y * RT_M;
  uint32_t local_col = threadIdx.x;
  for (uint32_t ko = 0; ko < N; ko+=S) {
    __syncthreads();
    for (uint32_t i = tid; i < ST_M * S; i+=nthreads) {
      uint32_t y = i / S;
      uint32_t x = i % S;
      uint32_t global_row = blockIdx.y * ST_M + y;
      uint32_t global_col = ko + x;
      sA[y][x] = (global_row < M && global_col < N) ? a[global_row * N + global_col] : 0.0f;
    }
    for (uint32_t j = tid; j < S * ST_P; j+=nthreads) {
      uint32_t y = j / ST_P;
      uint32_t x = j % ST_P;
      uint32_t global_row = ko + y;
      uint32_t global_col = blockIdx.x * ST_P + x;
      sB[y][x] = (global_row < N && global_col < P) ? b[global_row * P + global_col] : 0.0f;
    }
    __syncthreads();

    for (uint32_t ki = 0; ki < S; ++ki) {
      for (uint32_t i = 0; i < RT_M; i++) {
        a_temp[i] = sA[local_row + i][ki];
      }
      for (uint32_t j = 0; j < RT_P; j++) {
        b_temp[j] = sB[ki][local_col + j * B_STRIDE_X];
      }
      for (uint32_t i = 0; i < RT_M; i++) {
        for (uint32_t j = 0; j < RT_P; j++) {
          out_temp[i][j] += a_temp[i] * b_temp[j];
        }
      }
    }
  }

  uint32_t row_base = blockIdx.y * ST_M + local_row;
  uint32_t col_base = blockIdx.x * ST_P + local_col;
  for (uint32_t i = 0; i < RT_M; i++) {
    for (uint32_t j = 0; j < RT_P; j++) {
      if (row_base + i < M && col_base + j * B_STRIDE_X < P) {
        out[(row_base + i) * P + col_base + j * B_STRIDE_X] = out_temp[i][j];
      }
    }
  }
}

void Matmul(const CudaArray& a, const CudaArray& b, CudaArray* out, uint32_t M, uint32_t N,
            uint32_t P) {
  /**
   * Multiply two (compact) matrices into an output (also comapct) matrix.  You will want to look
   * at the lecture and notes on GPU-based linear algebra to see how to do this.  Since ultimately
   * mugrade is just evaluating correctness, you _can_ implement a version that simply parallelizes
   * over (i,j) entries in the output array.  However, to really get the full benefit of this
   * problem, we would encourage you to use cooperative fetching, shared memory register tiling, 
   * and other ideas covered in the class notes.  Note that unlike the tiled matmul function in
   * the CPU backend, here you should implement a single function that works across all size
   * matrices, whether or not they are a multiple of a tile size.  As with previous CUDA
   * implementations, this function here will largely just set up the kernel call, and you should
   * implement the logic in a separate MatmulKernel() call.
   * 
   *
   * Args:
   *   a: compact 2D array of size m x n
   *   b: comapct 2D array of size n x p
   *   out: compact 2D array of size m x p to write the output to
   *   M: rows of a / out
   *   N: columns of a / rows of b
   *   P: columns of b / out
   */

  /// BEGIN SOLUTION
  uint32_t tiles_M = (M + (ST_M) - 1) / (ST_M);
  uint32_t tiles_P = (P + (ST_P) - 1) / (ST_P);
  dim3 block(BASE_THREAD_NUM_X, BASE_THREAD_NUM_Y);
  dim3 grid(tiles_P, tiles_M);
  MatmulKernel<<<grid, block>>>(a.ptr, b.ptr, out->ptr, M, N, P);
  /// END SOLUTION
}

////////////////////////////////////////////////////////////////////////////////
// Max and sum reductions
////////////////////////////////////////////////////////////////////////////////

// Hierarchical version: one CUDA block handles one reduce_size-length range of
// `a` (i.e. one output element). Within the block, each thread strides through
// its slice of the range and folds it into a private partial (register), then
// all partials are combined via a shared-memory tree reduction (halving the
// active thread count each round, with a barrier between rounds) down to a
// single value, which thread 0 writes out.
template <typename Op>
__global__ void ReduceKernel(const scalar_t* a, scalar_t* out, size_t reduce_size, size_t size,
                              Op op, scalar_t init_val) {
  __shared__ scalar_t smem[BASE_THREAD_NUM];
  assert(blockDim.x <= BASE_THREAD_NUM);
  size_t tid = threadIdx.x;
  scalar_t val = init_val;
  for (size_t i = tid; i < reduce_size; i += blockDim.x) {
    val = op(val, a[blockIdx.x * reduce_size + i]);
  }
  smem[tid] = val;
  __syncthreads();

  for (size_t s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) {
      smem[tid] = op(smem[tid], smem[tid + s]);
    }
    __syncthreads();
  }

  if (tid == 0) {
    out[blockIdx.x] = smem[0];
  }
}

template <typename Op>
void ReduceApply(const CudaArray& a, CudaArray* out, size_t reduce_size, Op op, scalar_t init_val) {
  CudaDims dim = CudaOneDim(out->size * BASE_THREAD_NUM);
  ReduceKernel<<<dim.grid, dim.block>>>(a.ptr, out->ptr, reduce_size, out->size, op, init_val);
}

void ReduceMax(const CudaArray& a, CudaArray* out, size_t reduce_size) {
  /**
   * Reduce by taking maximum over `reduce_size` contiguous blocks.  Even though it is inefficient,
   * for simplicity you can perform each reduction in a single CUDA thread.
   * 
   * Args:
   *   a: compact array of size a.size = out.size * reduce_size to reduce over
   *   out: compact array to write into
   *   redice_size: size of the dimension to reduce over
   */
  /// BEGIN SOLUTION
  ReduceApply(a, out, reduce_size, MaximumOp(), -INFINITY);
  /// END SOLUTION
}



void ReduceSum(const CudaArray& a, CudaArray* out, size_t reduce_size) {
  /**
   * Reduce by taking summation over `reduce_size` contiguous blocks.  Again, for simplicity you 
   * can perform each reduction in a single CUDA thread.
   * 
   * Args:
   *   a: compact array of size a.size = out.size * reduce_size to reduce over
   *   out: compact array to write into
   *   redice_size: size of the dimension to reduce over
   */
  /// BEGIN SOLUTION
  ReduceApply(a, out, reduce_size, AddOp(), 0.0);
  /// END SOLUTION
}

}  // namespace cuda
}  // namespace needle

PYBIND11_MODULE(ndarray_backend_cuda, m) {
  namespace py = pybind11;
  using namespace needle;
  using namespace cuda;

  m.attr("__device_name__") = "cuda";
  m.attr("__tile_size__") = TILE;

  py::class_<CudaArray>(m, "Array")
      .def(py::init<size_t>(), py::return_value_policy::take_ownership)
      .def_readonly("size", &CudaArray::size)
      .def("ptr", &CudaArray::ptr_as_int);

  // return numpy array, copying from CPU
  m.def("to_numpy", [](const CudaArray& a, std::vector<size_t> shape, std::vector<size_t> strides,
                       size_t offset) {
    std::vector<size_t> numpy_strides = strides;
    std::transform(numpy_strides.begin(), numpy_strides.end(), numpy_strides.begin(),
                   [](size_t& c) { return c * ELEM_SIZE; });

    // copy memory to host
    scalar_t* host_ptr = (scalar_t*)std::malloc(a.size * ELEM_SIZE);
    if (host_ptr == 0) throw std::bad_alloc();
    cudaError_t err = cudaMemcpy(host_ptr, a.ptr, a.size * ELEM_SIZE, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));

    // return numpy array
    py::capsule deallocate_buffer(host_ptr, [](void* p) { free(p); });
    return py::array_t<scalar_t>(shape, numpy_strides, host_ptr + offset, deallocate_buffer);
  });

  // copy numpy array to GPU
  m.def("from_numpy", [](py::array_t<scalar_t> a, CudaArray* out) {
    cudaError_t err =
        cudaMemcpy(out->ptr, a.request().ptr, out->size * ELEM_SIZE, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
  });

  m.def("fill", Fill);
  m.def("compact", Compact);
  m.def("ewise_setitem", EwiseSetitem);
  m.def("scalar_setitem", ScalarSetitem);
  m.def("ewise_add", EwiseAdd);
  m.def("scalar_add", ScalarAdd);

  m.def("ewise_mul", EwiseMul);
  m.def("scalar_mul", ScalarMul);
  m.def("ewise_div", EwiseDiv);
  m.def("scalar_div", ScalarDiv);
  m.def("scalar_power", ScalarPower);

  m.def("ewise_maximum", EwiseMaximum);
  m.def("scalar_maximum", ScalarMaximum);
  m.def("ewise_eq", EwiseEq);
  m.def("scalar_eq", ScalarEq);
  m.def("ewise_ge", EwiseGe);
  m.def("scalar_ge", ScalarGe);

  m.def("ewise_log", EwiseLog);
  m.def("ewise_exp", EwiseExp);
  m.def("ewise_tanh", EwiseTanh);

  m.def("matmul", Matmul);

  m.def("reduce_max", ReduceMax);
  m.def("reduce_sum", ReduceSum);
}
