from numba import cuda

def get_device_properties():
    try:
        device = cuda.get_current_device()
        free_mem, total_mem = cuda.current_context().get_memory_info()

        print(f"Device: {device.name.decode()}")
        print(f"  Compute Capability: {device.compute_capability}")
        print(f"  Total Memory: {total_mem / 1e6:.2f} MB")
        print(f"  Free Memory: {free_mem / 1e6:.2f} MB")
        print(f"  Max Threads per Block: {device.MAX_THREADS_PER_BLOCK}")
        print(f"  Max Block Dimensions: {device.MAX_BLOCK_DIM_X}, {device.MAX_BLOCK_DIM_Y}, {device.MAX_BLOCK_DIM_Z}")
        print(f"  Max Grid Dimensions: {device.MAX_GRID_DIM_X}, {device.MAX_GRID_DIM_Y}, {device.MAX_GRID_DIM_Z}")
        print(f"  Warp Size: {device.WARP_SIZE}")
        print(f"  Shared Memory per Block: {device.MAX_SHARED_MEMORY_PER_BLOCK / 1024:.1f} KB")

    except cuda.cudadrv.error.CudaSupportError:
        print("No CUDA-capable devices found.")

if __name__ == "__main__":
    get_device_properties()


