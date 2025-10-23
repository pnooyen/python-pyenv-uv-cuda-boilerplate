import torch
import sys
import platform
from typing import Optional


def get_gpu_info() -> Optional[dict]:
    """Get detailed GPU information if CUDA is available."""
    if not torch.cuda.is_available():
        return None
    
    gpu_info = {
        'device_count': torch.cuda.device_count(),
        'current_device': torch.cuda.current_device(),
        'device_name': torch.cuda.get_device_name(0),
        'device_capability': torch.cuda.get_device_capability(0),
        'device_properties': torch.cuda.get_device_properties(0),
        'memory_allocated': torch.cuda.memory_allocated(0),
        'memory_reserved': torch.cuda.memory_reserved(0),
        'max_memory_allocated': torch.cuda.max_memory_allocated(0),
    }
    return gpu_info


def test_cuda_operations() -> bool:
    """Test basic CUDA operations to verify GPU functionality."""
    try:
        # Test tensor creation on GPU
        x = torch.randn(1000, 1000, device='cuda')
        y = torch.randn(1000, 1000, device='cuda')
        
        # Test matrix multiplication
        z = torch.mm(x, y)
        
        # Test memory allocation
        large_tensor = torch.randn(5000, 5000, device='cuda')
        
        # Clean up
        del x, y, z, large_tensor
        torch.cuda.empty_cache()
        
        return True
    except Exception as e:
        print(f"CUDA operations test failed: {e}")
        return False


def check_rtx_5070_ti_compatibility() -> bool:
    """Check if the GPU is compatible with RTX 5070 Ti specifications."""
    if not torch.cuda.is_available():
        return False
    
    gpu_info = get_gpu_info()
    if not gpu_info:
        return False
    
    device_name = gpu_info['device_name'].lower()
    
    # Check for RTX 5070 Ti or similar RTX 50 series
    rtx_50_series_indicators = [
        'rtx 5070',
        'rtx 5080',
        'rtx 5090',
        'geforce rtx 5070',
        'geforce rtx 5080',
        'geforce rtx 5090'
    ]
    
    return any(indicator in device_name for indicator in rtx_50_series_indicators)


def display_system_info():
    """Display system and PyTorch information."""
    print("=" * 60)
    print("SYSTEM INFORMATION")
    print("=" * 60)
    print(f"Python version: {sys.version}")
    print(f"Platform: {platform.platform()}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"cuDNN version: {torch.backends.cudnn.version()}")
        print(f"cuDNN enabled: {torch.backends.cudnn.enabled}")
    else:
        print("CUDA is not available - PyTorch will use CPU only")
    
    print()


def display_gpu_info():
    """Display detailed GPU information."""
    print("=" * 60)
    print("GPU INFORMATION")
    print("=" * 60)
    
    gpu_info = get_gpu_info()
    if not gpu_info:
        print("No GPU information available (CUDA not available)")
        return
    
    print(f"GPU Count: {gpu_info['device_count']}")
    print(f"Current Device: {gpu_info['current_device']}")
    print(f"Device Name: {gpu_info['device_name']}")
    print(f"Compute Capability: {gpu_info['device_capability']}")
    
    props = gpu_info['device_properties']
    print(f"Total Memory: {props.total_memory / (1024**3):.2f} GB")
    print(f"Memory Allocated: {gpu_info['memory_allocated'] / (1024**2):.2f} MB")
    print(f"Memory Reserved: {gpu_info['memory_reserved'] / (1024**2):.2f} MB")
    print(f"Max Memory Allocated: {gpu_info['max_memory_allocated'] / (1024**2):.2f} MB")
    
    # Check RTX 5070 Ti compatibility
    is_rtx_5070_ti = check_rtx_5070_ti_compatibility()
    print(f"RTX 5070 Ti Compatible: {'Yes' if is_rtx_5070_ti else 'No'}")
    
    print()


def run_gpu_tests():
    """Run comprehensive GPU tests."""
    print("=" * 60)
    print("GPU FUNCTIONALITY TESTS")
    print("=" * 60)
    
    if not torch.cuda.is_available():
        print("❌ CUDA is not available - cannot run GPU tests")
        return False
    
    print("Testing CUDA operations...")
    cuda_test_passed = test_cuda_operations()
    
    if cuda_test_passed:
        print("✅ CUDA operations test: PASSED")
        
        # Test memory allocation
        try:
            print("Testing memory allocation...")
            test_tensor = torch.randn(10000, 10000, device='cuda')
            memory_used = torch.cuda.memory_allocated() / (1024**2)
            print(f"✅ Memory allocation test: PASSED ({memory_used:.2f} MB allocated)")
            del test_tensor
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"❌ Memory allocation test: FAILED - {e}")
            return False
        
        # Test tensor operations
        try:
            print("Testing tensor operations...")
            a = torch.randn(1000, 1000, device='cuda')
            b = torch.randn(1000, 1000, device='cuda')
            c = torch.matmul(a, b)
            result_sum = torch.sum(c)
            print(f"✅ Tensor operations test: PASSED (result sum: {result_sum.item():.2f})")
            del a, b, c
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"❌ Tensor operations test: FAILED - {e}")
            return False
        
        return True
    else:
        print("❌ CUDA operations test: FAILED")
        return False


def main():
    """Main function to check PyTorch GPU readiness."""
    print("PyTorch GPU Readiness Check for RTX 5070 Ti")
    print("=" * 60)
    
    # Display system information
    display_system_info()
    
    # Display GPU information
    display_gpu_info()
    
    # Run GPU tests
    gpu_tests_passed = run_gpu_tests()
    
    # Final summary
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    if torch.cuda.is_available() and gpu_tests_passed:
        print("🎉 PyTorch is ready to use with your GPU!")
        print("✅ CUDA is available and functional")
        print("✅ GPU operations are working correctly")
        
        gpu_info = get_gpu_info()
        if gpu_info:
            is_rtx_5070_ti = check_rtx_5070_ti_compatibility()
            if is_rtx_5070_ti:
                print("✅ RTX 5070 Ti compatibility confirmed")
            else:
                print("⚠️  GPU detected but may not be RTX 5070 Ti")
                print(f"   Detected GPU: {gpu_info['device_name']}")
    else:
        print("❌ PyTorch GPU setup has issues")
        if not torch.cuda.is_available():
            print("   - CUDA is not available")
        if not gpu_tests_passed:
            print("   - GPU functionality tests failed")
    
    print("\nTo use GPU in your code, use:")
    print("device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')")
    print("tensor = torch.randn(100, 100, device=device)")


if __name__ == "__main__":
    main()
