using System.Collections.ObjectModel;
using System.Diagnostics;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using InferenceDemo.Services;

namespace InferenceDemo.ViewModels;

// File dialogs live behind an interface so the view model has no UI dependency.
public interface IFileDialogService
{
    string? OpenImage();
}

public sealed class DetectionViewModel
{
    public DetectionViewModel(Detection d, double strokeThickness, double fontSize)
    {
        Label = d.Label;
        Score = d.Score;
        X = d.X; Y = d.Y; Width = d.Width; Height = d.Height;
        StrokeThickness = strokeThickness;
        FontSize = fontSize;
        Brush = ClassBrush(d.ClassId);
    }

    public string Label { get; }
    public float Score { get; }
    public double X { get; }
    public double Y { get; }
    public double Width { get; }
    public double Height { get; }
    public double StrokeThickness { get; }
    public double FontSize { get; }
    public Brush Brush { get; }
    public string Caption => $"{Label} {Score:0.00}";
    public string BoxText => $"{X:0}, {Y:0}, {Width:0}, {Height:0}";

    private static Brush ClassBrush(int id)
    {
        // same colour formula as the native overlay (BGR there, RGB here)
        var b = new SolidColorBrush(Color.FromRgb((byte)((id * 199 + 160) % 256), (byte)((id * 141 + 90) % 256),
            (byte)((id * 67 + 40) % 256)));
        b.Freeze();
        return b;
    }
}

public sealed class MainViewModel : ObservableObject, IDisposable
{
    private readonly IFileDialogService _dialogs;
    private InferenceEngine? _engine;
    private BgrImage? _image;

    private string _modelPath;
    private BitmapSource? _imageSource;
    private double _imageWidth, _imageHeight;
    private string _timingText = "";
    private string _status = "모델을 로드하세요.";

    public MainViewModel(IFileDialogService dialogs, string? defaultModelPath)
    {
        _dialogs = dialogs;
        _modelPath = defaultModelPath ?? "";
        LoadModelCommand = new AsyncCommand(LoadModelAsync, () => !string.IsNullOrWhiteSpace(ModelPath));
        OpenImageCommand = new AsyncCommand(OpenImageAsync, () => _engine != null);
        BenchmarkCommand = new AsyncCommand(() => BenchmarkAsync(100), () => _engine != null && _image != null);
    }

    public ObservableCollection<DetectionViewModel> Detections { get; } = new();

    public ICommand LoadModelCommand { get; }
    public ICommand OpenImageCommand { get; }
    public ICommand BenchmarkCommand { get; }

    public string ModelPath { get => _modelPath; set => Set(ref _modelPath, value); }
    public BitmapSource? ImageSource { get => _imageSource; private set => Set(ref _imageSource, value); }
    public double ImageWidth { get => _imageWidth; private set => Set(ref _imageWidth, value); }
    public double ImageHeight { get => _imageHeight; private set => Set(ref _imageHeight, value); }
    public string TimingText { get => _timingText; private set => Set(ref _timingText, value); }
    public string Status { get => _status; private set => Set(ref _status, value); }

    private async Task LoadModelAsync()
    {
        Status = "모델 로드 중...";
        var path = ModelPath;
        try
        {
            var sw = Stopwatch.StartNew();
            var engine = await Task.Run(() => new InferenceEngine(path));
            _engine?.Dispose();
            _engine = engine;
            Status = $"모델 로드 완료 ({sw.ElapsedMilliseconds} ms). 이미지를 여세요.";
        }
        catch (Exception ex)
        {
            Status = "모델 로드 실패: " + ex.Message;
        }
    }

    // Startup path used by `--image`: load the model, then run one image.
    public async Task StartAsync(string? imagePath)
    {
        await LoadModelAsync();
        if (imagePath != null) await DetectFileAsync(imagePath);
    }

    private async Task OpenImageAsync()
    {
        var path = _dialogs.OpenImage();
        if (path != null) await DetectFileAsync(path);
    }

    private async Task DetectFileAsync(string path)
    {
        if (_engine is null) return;
        try
        {
            var engine = _engine;
            Status = "추론 중...";
            var (image, result) = await Task.Run(() =>
            {
                var img = BgrImage.FromFile(path);
                return (img, engine.Detect(img));
            });
            _image = image;
            ShowResult(image, result);
            Status = $"{System.IO.Path.GetFileName(path)} ({image.Width}x{image.Height})";
        }
        catch (Exception ex)
        {
            Status = "추론 실패: " + ex.Message;
        }
    }

    private void ShowResult(BgrImage image, DetectionResult result)
    {
        ImageSource = image.ToBitmapSource();
        ImageWidth = image.Width;
        ImageHeight = image.Height;
        double stroke = Math.Max(2, Math.Min(image.Width, image.Height) / 400.0);
        double font = Math.Max(12, Math.Min(image.Width, image.Height) / 40.0);
        Detections.Clear();
        foreach (var d in result.Detections) Detections.Add(new DetectionViewModel(d, stroke, font));
        var t = result.Timing;
        TimingText = $"{result.Detections.Count}개 검출 | 전처리 {t.PreprocessMs:0.0} ms · 추론 {t.InferenceMs:0.0} ms · " +
                     $"후처리 {t.PostprocessMs:0.00} ms · 합계 {t.TotalMs:0.0} ms";
    }

    private async Task BenchmarkAsync(int iterations)
    {
        if (_engine is null || _image is null) return;
        var (engine, image) = (_engine, _image);
        Status = $"{iterations}회 반복 실행 중...";
        var r = await Task.Run(() => Benchmark.Run(engine, image, iterations));
        Status = $"{iterations}회 평균 {r.AvgTotalMs:0.0} ms | private memory {r.PrivateMbBefore:0.0} → {r.PrivateMbAfter:0.0} MB";
    }

    public void Dispose() => _engine?.Dispose();
}

public readonly record struct BenchmarkResult(double AvgTotalMs, double PrivateMbBefore, double PrivateMbAfter);

public static class Benchmark
{
    public static BenchmarkResult Run(InferenceEngine engine, BgrImage image, int iterations)
    {
        using var proc = Process.GetCurrentProcess();
        engine.Detect(image); // warm-up
        proc.Refresh();
        double before = proc.PrivateMemorySize64 / 1048576.0;
        double sum = 0;
        for (int i = 0; i < iterations; i++) sum += engine.Detect(image).Timing.TotalMs;
        proc.Refresh();
        return new BenchmarkResult(sum / iterations, before, proc.PrivateMemorySize64 / 1048576.0);
    }
}
