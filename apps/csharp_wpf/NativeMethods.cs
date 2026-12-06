using System.Runtime.InteropServices;

namespace InferenceDemo;

// P/Invoke declarations mirroring include/inference_core.h.
// Struct layouts must match the C side exactly (sequential, no packing changes).
internal static class NativeMethods
{
    private const string Dll = "InferenceCore.dll";

    public const int IC_OK = 0;

    [StructLayout(LayoutKind.Sequential)]
    public struct IcConfig
    {
        public int InputWidth;
        public int InputHeight;
        public float ScoreThreshold;
        public float NmsThreshold;
        public int NumThreads;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct IcDetection
    {
        public float X, Y, Width, Height;
        public float Score;
        public int ClassId;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct IcTiming
    {
        public double PreprocessMs;
        public double InferenceMs;
        public double PostprocessMs;
        public double TotalMs;
    }

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int ic_abi_version();

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern void ic_default_config(out IcConfig cfg);

    // The C side hands the path to OpenCV as a narrow (ANSI code page) string.
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl, CharSet = CharSet.Ansi, BestFitMapping = false)]
    public static extern IntPtr ic_create([MarshalAs(UnmanagedType.LPStr)] string modelPath, ref IcConfig cfg);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern void ic_destroy(IntPtr engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int ic_detect_bgr(IntPtr engine, IntPtr bgr, int width, int height, int stride,
        [Out] IcDetection[] output, int capacity, out int outCount, out IcTiming timing);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int ic_draw_detections(IntPtr bgr, int width, int height, int stride,
        [In] IcDetection[] dets, int count);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    private static extern IntPtr ic_class_name(int classId);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    private static extern IntPtr ic_last_error(IntPtr engine);

    public static string ClassName(int classId) => Marshal.PtrToStringAnsi(ic_class_name(classId)) ?? "?";
    public static string LastError(IntPtr engine) => Marshal.PtrToStringAnsi(ic_last_error(engine)) ?? "";
}
