using System.IO;
using System.Windows;
using System.Windows.Media.Imaging;
using InferenceDemo.Services;
using InferenceDemo.ViewModels;

namespace InferenceDemo;

// InferenceDemo.exe                                    -> WPF UI
// InferenceDemo.exe --model m.onnx [--image a.jpg]    -> UI, model loaded (and image run) at startup
// InferenceDemo.exe --selftest m.onnx in.jpg out.jpg [N]
//                                                      -> headless: detect, save overlay, optional N-run benchmark
public partial class App : Application
{
    protected override void OnStartup(StartupEventArgs e)
    {
        base.OnStartup(e);
        var args = e.Args;
        if (args.Length >= 4 && args[0] == "--selftest")
        {
            int rc;
            try { rc = SelfTest(args[1], args[2], args[3], args.Length >= 5 ? int.Parse(args[4]) : 0); }
            catch (Exception ex) { Console.WriteLine("error: " + ex.Message); rc = 1; }
            Shutdown(rc);
            return;
        }

        string? model = ArgValue(args, "--model");
        string? image = ArgValue(args, "--image");
        var vm = new MainViewModel(new FileDialogService(), model != null ? Path.GetFullPath(model) : DefaultModelPath());
        var window = new MainWindow(vm);
        MainWindow = window;
        window.Show();
        if (model != null || image != null) _ = vm.StartAsync(image != null ? Path.GetFullPath(image) : null);
    }

    private static string? ArgValue(string[] args, string name)
    {
        int i = Array.IndexOf(args, name);
        return i >= 0 && i + 1 < args.Length ? args[i + 1] : null;
    }

    private static string? DefaultModelPath()
    {
        // walk up from the exe folder to find models/yolox_s.onnx in the repo
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir != null; dir = dir.Parent)
        {
            var p = Path.Combine(dir.FullName, "models", "yolox_s.onnx");
            if (File.Exists(p)) return p;
        }
        return null;
    }

    private static int SelfTest(string model, string input, string output, int benchIterations)
    {
        using var engine = new InferenceEngine(Path.GetFullPath(model));
        var image = BgrImage.FromFile(Path.GetFullPath(input));
        var r = engine.Detect(image);
        var t = r.Timing;
        Console.WriteLine($"{Path.GetFileName(input)}: {r.Detections.Count} objects | pre {t.PreprocessMs:0.0} ms, " +
                          $"infer {t.InferenceMs:0.0} ms, post {t.PostprocessMs:0.00} ms, total {t.TotalMs:0.0} ms");
        foreach (var d in r.Detections)
            Console.WriteLine($"    {d.Label,-14} {d.Score:0.00}  [{d.X:0}, {d.Y:0}, {d.Width:0}, {d.Height:0}]");

        var overlay = image.Clone();
        InferenceEngine.DrawOverlay(overlay, r.Detections);
        var encoder = new JpegBitmapEncoder { QualityLevel = 92 };
        encoder.Frames.Add(BitmapFrame.Create(overlay.ToBitmapSource()));
        using (var fs = File.Create(output)) encoder.Save(fs);
        Console.WriteLine($"    saved: {output}");

        if (benchIterations > 0)
        {
            var b = Benchmark.Run(engine, image, benchIterations);
            Console.WriteLine($"bench {benchIterations} runs: avg total {b.AvgTotalMs:0.00} ms, " +
                              $"private memory {b.PrivateMbBefore:0.0} -> {b.PrivateMbAfter:0.0} MB");
        }
        return 0;
    }
}
