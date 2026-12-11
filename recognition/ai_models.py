import os
import multiprocessing
import onnxruntime as ort
from ai_engine import Detector, Embedder, AIEngineConfig

# Unlock CPU threads for C++ ONNX Runtime and BLAS operations
cpu_count_int = multiprocessing.cpu_count()
cpu_count_str = str(cpu_count_int)
os.environ["OMP_NUM_THREADS"] = cpu_count_str
os.environ["MKL_NUM_THREADS"] = cpu_count_str
os.environ["OPENBLAS_NUM_THREADS"] = cpu_count_str
os.environ["NUMEXPR_NUM_THREADS"] = cpu_count_str

try:
    default_so = ort.SessionOptions()
    default_so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    default_so.execution_mode = ort.ExecutionMode.ORT_PARALLEL
    default_so.intra_op_num_threads = cpu_count_int
    default_so.inter_op_num_threads = cpu_count_int
except Exception:
    pass

# Singleton AI models preloaded once at application startup
DETECTOR_CONFIG = AIEngineConfig(detector_size=(480, 480))
GLOBAL_DETECTOR = Detector(config=DETECTOR_CONFIG)
GLOBAL_EMBEDDER = Embedder()
