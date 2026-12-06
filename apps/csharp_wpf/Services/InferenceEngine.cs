using System.Runtime.InteropServices;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using static InferenceDemo.NativeMethods;

namespace InferenceDemo.Services;

public sealed record Detection(string Label, int ClassId, float Score, float X, float Y, float Width, float Height);

public readonly record struct StageTiming(double PreprocessMs, double InferenceMs, double PostprocessMs, double TotalMs);

public sealed record DetectionResult(IReadOnlyList<Detection> Detections, StageTiming Timing);

// 8-bit BGR pixel buffer, the format the native module expects.
public sealed class BgrImage
{
    public BgrImage(int width, int height)
    {
        Width = width;
        Height = height;
        Stride = (width * 3 + 3) & ~3;
        Pixels = new byte[Stride * height];
    }

    public int Width { get; }
    public int Height { get; }
    public int Stride { get; }
    public byte[] Pixels { get; }

    public static BgrImage FromFile(string path)
    {
        var decoded = new BitmapImage();
        decoded.BeginInit();
        decoded.UriSource = new Uri(path, UriKind.Absolute);
        decoded.CacheOption = BitmapCacheOption.OnLoad;
        decoded.CreateOptions = BitmapCreateOptions.IgnoreColorProfile;
        decoded.EndInit();
        var bgr = new FormatConvertedBitmap(decoded, PixelFormats.Bgr24, null, 0);
        var img = new BgrImage(bgr.PixelWidth, bgr.PixelHeight);
        bgr.CopyPixels(img.Pixels, img.Stride, 0);
        return img;
    }

    public BitmapSource ToBitmapSource()
    {
        var bmp = BitmapSource.Create(Width, Height, 96, 96, PixelFormats.Bgr24, null, Pixels, Stride);
        bmp.Freeze();
        return bmp;
    }

    public BgrImage Clone()
    {
        var c = new BgrImage(Width, Height);
        Buffer.BlockCopy(Pixels, 0, c.Pixels, 0, Pixels.Length);
        return c;
    }
}

// Managed wrapper over the native engine handle. Not thread-safe (same as the C API),
// so callers serialise access (the view model runs one job at a time).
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

    public DetectionResult Detect(BgrImage image)
    {
        ObjectDisposedException.ThrowIf(_handle == IntPtr.Zero, this);
        var pin = GCHandle.Alloc(image.Pixels, GCHandleType.Pinned);
        try
        {
            int rc = ic_detect_bgr(_handle, pin.AddrOfPinnedObject(), image.Width, image.Height, image.Stride,
                _buffer, _buffer.Length, out int count, out IcTiming t);
            if (rc != IC_OK)
                throw new InvalidOperationException($"ic_detect_bgr failed ({rc}): {LastError(_handle)}");

            var list = new List<Detection>(count);
            for (int i = 0; i < count; i++)
            {
                var d = _buffer[i];
                list.Add(new Detection(ClassName(d.ClassId), d.ClassId, d.Score, d.X, d.Y, d.Width, d.Height));
            }
            return new DetectionResult(list, new StageTiming(t.PreprocessMs, t.InferenceMs, t.PostprocessMs, t.TotalMs));
        }
        finally
        {
            pin.Free();
        }
    }

    // Draws boxes into the image with the native module (used for saving files).
    public static void DrawOverlay(BgrImage image, IReadOnlyList<Detection> detections)
    {
        var dets = detections.Select(d => new IcDetection
            { X = d.X, Y = d.Y, Width = d.Width, Height = d.Height, Score = d.Score, ClassId = d.ClassId }).ToArray();
        var pin = GCHandle.Alloc(image.Pixels, GCHandleType.Pinned);
        try
        {
            ic_draw_detections(pin.AddrOfPinnedObject(), image.Width, image.Height, image.Stride, dets, dets.Length);
        }
        finally
        {
            pin.Free();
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
