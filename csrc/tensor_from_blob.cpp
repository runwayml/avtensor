// Exposes `at::from_blob` with a deleter to Rust. tch-rs wraps only the
// non-owning overload (`at_tensor_of_blob`); this one lets a buffer allocated
// outside torch's CPU allocator be owned by a tensor and freed by `deleter`
// when the last reference goes away. See src/alloc.rs for why. Also swaps
// storage buffers and trims storage sizes, which tch-rs has no bindings for
// (see `grow_rows` and `trim_rows`).
#include <ATen/ATen.h>
#include <c10/core/Event.h>
#include <c10/core/Stream.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

extern "C" {

typedef void (*avtensor_blob_deleter)(void *data, void *ctx);

// Wraps `data` in a contiguous CPU tensor of `sizes` and element type
// `scalar_type` (a c10::ScalarType value). Ownership of `data` moves to the
// tensor's storage: `deleter(data, ctx)` runs when the last tensor sharing
// that storage is released, on whichever thread releases it.
//
// Returns a heap-allocated at::Tensor, the object tch-rs calls `C_tensor`
// and frees with `at_free`. On failure returns nullptr and, if `err` is not
// null, stores a malloc'd message in *err that the caller frees.
void *avtensor_tensor_from_blob(void *data, const int64_t *sizes, size_t ndim,
                                int32_t scalar_type,
                                avtensor_blob_deleter deleter, void *ctx,
                                char **err) {
  try {
    auto options = at::TensorOptions()
                       .dtype(static_cast<at::ScalarType>(scalar_type))
                       .device(at::kCPU);
    at::Tensor tensor = at::from_blob(
        data, at::IntArrayRef(sizes, ndim),
        [deleter, ctx](void *p) { deleter(p, ctx); }, options);
    return new at::Tensor(std::move(tensor));
  } catch (const std::exception &e) {
    if (err) *err = strdup(e.what());
    return nullptr;
  } catch (...) {
    if (err) *err = strdup("unknown exception in at::from_blob");
    return nullptr;
  }
}

// Swaps the buffers of `a`'s and `b`'s storages (data and byte size). Every
// tensor sharing a storage, views included, sees its new buffer. Returns
// nullptr on success, or a malloc'd message the caller frees.
char *avtensor_swap_storage_buffers(const at::Tensor *a, const at::Tensor *b) {
  try {
    c10::StorageImpl *sa = a->storage().unsafeGetStorageImpl();
    c10::StorageImpl *sb = b->storage().unsafeGetStorageImpl();
    const size_t a_bytes = sa->nbytes();
    const size_t b_bytes = sb->nbytes();
    at::DataPtr b_data = sb->set_data_ptr(at::DataPtr(nullptr, b->device()));
    at::DataPtr a_data = sa->set_data_ptr(std::move(b_data));
    sb->set_data_ptr(std::move(a_data));
    sa->set_nbytes(b_bytes);
    sb->set_nbytes(a_bytes);
    return nullptr;
  } catch (const std::exception &e) {
    return strdup(e.what());
  } catch (...) {
    return strdup("unknown exception swapping storage buffers");
  }
}

// Lowers the byte size of `t`'s storage to `nbytes`, keeping its buffer (the
// deleter frees the whole allocation as before). Returns nullptr on success,
// or a malloc'd message the caller frees.
char *avtensor_trim_storage(const at::Tensor *t, size_t nbytes) {
  try {
    c10::StorageImpl *storage = t->storage().unsafeGetStorageImpl();
    if (nbytes > storage->nbytes()) {
      return strdup("trimming cannot grow a storage");
    }
    storage->set_nbytes(nbytes);
    return nullptr;
  } catch (const std::exception &e) {
    return strdup(e.what());
  } catch (...) {
    return strdup("unknown exception trimming a storage");
  }
}

// An uninitialised contiguous pinned CPU tensor from torch's caching host
// allocator (needs torch's CUDA backend loaded, as it is once torch.cuda is
// initialised). Returns nullptr and a malloc'd message in *err on failure.
void *avtensor_empty_pinned(const int64_t *sizes, size_t ndim,
                            int32_t scalar_type, char **err) {
  try {
    auto options = at::TensorOptions()
                       .dtype(static_cast<at::ScalarType>(scalar_type))
                       .device(at::kCPU)
                       .pinned_memory(true);
    return new at::Tensor(at::empty(at::IntArrayRef(sizes, ndim), options));
  } catch (const std::exception &e) {
    if (err) *err = strdup(e.what());
    return nullptr;
  } catch (...) {
    if (err) *err = strdup("unknown exception in pinned at::empty");
    return nullptr;
  }
}

// dst.copy_(src, non_blocking). Returns nullptr on success, or a malloc'd
// message the caller frees.
char *avtensor_copy_(const at::Tensor *dst, const at::Tensor *src, bool non_blocking) {
  try {
    const_cast<at::Tensor *>(dst)->copy_(*src, non_blocking);
    return nullptr;
  } catch (const std::exception &e) {
    return strdup(e.what());
  } catch (...) {
    return strdup("unknown exception copying a tensor");
  }
}

namespace {

// Side streams released by exited threads, for the next threads to take: the
// caching allocator keeps memory per stream, so recycling streams bounds it
// by the threads decoding at once rather than by every thread that ever did.
// Leaked, so threads exiting during process teardown can still return theirs.
std::mutex &free_streams_mutex() {
  static std::mutex *m = new std::mutex();
  return *m;
}
std::vector<c10::Stream> &free_streams() {
  static std::vector<c10::Stream> *v = new std::vector<c10::Stream>();
  return *v;
}

// A thread's side streams, returned to the free list when the thread exits.
struct ThreadStreams {
  std::vector<c10::Stream> streams;
  ~ThreadStreams() {
    std::lock_guard<std::mutex> lock(free_streams_mutex());
    for (const auto &s : streams) {
      free_streams().push_back(s);
    }
  }
};

}  // namespace

// This thread's side stream on CUDA `device`: a non-blocking stream, kept for
// the thread's lifetime. Reuses one an exited thread released, else takes one
// from torch's pool. Writes its stream id and its cudaStream_t.
char *avtensor_side_stream(int8_t device, int64_t *id, void **handle) {
  try {
    thread_local ThreadStreams mine;
    const c10::impl::DeviceGuardImplInterface *impl =
        c10::impl::getDeviceGuardImpl(c10::DeviceType::CUDA);
    const c10::Stream *found = nullptr;
    for (const auto &s : mine.streams) {
      if (s.device_index() == device) {
        found = &s;
      }
    }
    if (found == nullptr) {
      std::optional<c10::Stream> reused;
      {
        std::lock_guard<std::mutex> lock(free_streams_mutex());
        auto &free = free_streams();
        for (auto it = free.begin(); it != free.end(); ++it) {
          if (it->device_index() == device) {
            reused = *it;
            free.erase(it);
            break;
          }
        }
      }
      c10::Device dev(c10::DeviceType::CUDA, device);
      mine.streams.push_back(reused ? *reused : impl->getStreamFromGlobalPool(dev, false));
      found = &mine.streams.back();
    }
    *id = found->id();
    *handle = impl->getStreamNativeHandle(*found);
    return nullptr;
  } catch (const std::exception &e) {
    return strdup(e.what());
  } catch (...) {
    return strdup("unknown exception getting a CUDA stream");
  }
}

// Makes stream `id` torch's current stream on CUDA `device` for this thread;
// writes the stream it replaces.
char *avtensor_exchange_stream(int8_t device, int64_t id, int64_t *previous) {
  try {
    const c10::impl::DeviceGuardImplInterface *impl =
        c10::impl::getDeviceGuardImpl(c10::DeviceType::CUDA);
    c10::Stream stream = c10::Stream::unpack3(id, device, c10::DeviceType::CUDA);
    *previous = impl->exchangeStream(stream).id();
    return nullptr;
  } catch (const std::exception &e) {
    return strdup(e.what());
  } catch (...) {
    return strdup("unknown exception setting the CUDA stream");
  }
}

// Blocks until the work queued on stream `id` of CUDA `device` has finished.
char *avtensor_synchronize_stream(int8_t device, int64_t id) {
  try {
    c10::Stream::unpack3(id, device, c10::DeviceType::CUDA).synchronize();
    return nullptr;
  } catch (const std::exception &e) {
    return strdup(e.what());
  } catch (...) {
    return strdup("unknown exception synchronizing a CUDA stream");
  }
}

// Makes stream `waiter` of CUDA `device` wait (on the GPU, without blocking
// the host) for the work queued so far on its stream `waited`.
char *avtensor_wait_stream(int8_t device, int64_t waiter_id, int64_t waited_id) {
  try {
    c10::Stream waited = c10::Stream::unpack3(waited_id, device, c10::DeviceType::CUDA);
    c10::Stream waiter = c10::Stream::unpack3(waiter_id, device, c10::DeviceType::CUDA);
    if (waited == waiter) {
      return nullptr;
    }
    c10::Event event(c10::DeviceType::CUDA);
    event.record(waited);
    event.block(waiter);
    return nullptr;
  } catch (const std::exception &e) {
    return strdup(e.what());
  } catch (...) {
    return strdup("unknown exception ordering CUDA streams");
  }
}

}  // extern "C"
