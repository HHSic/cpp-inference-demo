using System.Drawing;
using System.Drawing.Imaging;
using static InferenceDemo.NativeMethods;

namespace InferenceDemo;

public sealed record Detection(string Label, float Score, RectangleF Box);

public sealed record DetectionResult(IReadOnlyList<Detection> Detections, IcTimingInfo Timing);

public readonly record struct IcTimingInfo(double PreprocessMs, double InferenceMs, double PostprocessMs, double TotalMs);

// Managed wrapper over the native engine handle. Not thread-safe (same as the C API).
public sealed class InferenceEngine : IDisposable
{
    private const int MaxDetections = 300;
    private IntPtr _handle;
    private readonly IcDetection[] _buffer = new IcDetection[MaxDetections]; // reused for every call

    public InferenceEngine(string modelPath, float scoreThreshold = 0.35f)
    {
        if (ic_abi_version() != 1)
            throw new InvalidOperationException($"InferenceCore ABI mismatch: {ic_abi_version()}");
        ic_default_config(out var cfg);
        cfg.ScoreThreshold = scoreThreshold;
        _handle = ic_create(modelPath, ref cfg);
        if (_handle == IntPtr.Zero)
            throw new InvalidOperationException("ic_create failed: " + LastError(IntPtr.Zero));
    }

    // Runs detection on the bitmap. When drawOverlay is true the boxes are drawn
    // into the bitmap by the native module.
    public DetectionResult Detect(Bitmap bitmap, bool drawOverlay)
    {
        ObjectDisposedException.ThrowIf(_handle == IntPtr.Zero, this);
        var rect = new Rectangle(0, 0, bitmap.Width, bitmap.Height);
        // Format24bppRgb is laid out in memory as B,G,R - exactly what the DLL expects.
        BitmapData data = bitmap.LockBits(rect, ImageLockMode.ReadWrite, PixelFormat.Format24bppRgb);
        try
        {
            int rc = ic_detect_bgr(_handle, data.Scan0, data.Width, data.Height, data.Stride,
                _buffer, _buffer.Length, out int count, out IcTiming t);
            if (rc != IC_OK)
                throw new InvalidOperationException($"ic_detect_bgr failed ({rc}): {LastError(_handle)}");

            if (drawOverlay)
                ic_draw_detections(data.Scan0, data.Width, data.Height, data.Stride, _buffer, count);

            var list = new List<Detection>(count);
            for (int i = 0; i < count; i++)
            {
                var d = _buffer[i];
                list.Add(new Detection(ClassName(d.ClassId), d.Score, new RectangleF(d.X, d.Y, d.Width, d.Height)));
            }
            return new DetectionResult(list, new IcTimingInfo(t.PreprocessMs, t.InferenceMs, t.PostprocessMs, t.TotalMs));
        }
        finally
        {
            bitmap.UnlockBits(data);
        }
    }

    public void Dispose()
    {
        if (_handle != IntPtr.Zero)
        {
            ic_destroy(_handle);
            _handle = IntPtr.Zero;
        }
    }
}
