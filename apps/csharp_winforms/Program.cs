using System.Drawing.Imaging;

namespace InferenceDemo;

internal static class Program
{
    // InferenceDemo.exe                                  -> WinForms UI
    // InferenceDemo.exe --model m.onnx                   -> UI with the model path filled in
    // InferenceDemo.exe --selftest m.onnx in.jpg out.jpg [N]
    //                                                    -> headless: detect, save overlay, optional N-run benchmark
    [STAThread]
    private static int Main(string[] args)
    {
        if (args.Length >= 4 && args[0] == "--selftest")
            return SelfTest(args[1], args[2], args[3], args.Length >= 5 ? int.Parse(args[4]) : 0);

        ApplicationConfiguration.Initialize();
        string? model = args.Length >= 2 && args[0] == "--model" ? args[1] : DefaultModelPath();
        Application.Run(new MainForm(model));
        return 0;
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
        // WinExe has no console attached; write to a file-friendly stdout anyway (redirect works).
        using var engine = new InferenceEngine(model);
        using var bmp = ImageIO.Load24bpp(input);
        var r = engine.Detect(bmp, drawOverlay: true);
        bmp.Save(output, ImageFormat.Jpeg);
        var t = r.Timing;
        Console.WriteLine($"{Path.GetFileName(input)}: {r.Detections.Count} objects | pre {t.PreprocessMs:0.0} ms, " +
                          $"infer {t.InferenceMs:0.0} ms, post {t.PostprocessMs:0.00} ms, total {t.TotalMs:0.0} ms");
        foreach (var d in r.Detections)
            Console.WriteLine($"    {d.Label,-14} {d.Score:0.00}  [{d.Box.X:0}, {d.Box.Y:0}, {d.Box.Width:0}, {d.Box.Height:0}]");
        Console.WriteLine($"    saved: {output}");

        if (benchIterations > 0)
        {
            using var clean = ImageIO.Load24bpp(input);
            var (avg, m0, m1) = Benchmark.Run(engine, clean, benchIterations);
            Console.WriteLine($"bench {benchIterations} runs: avg total {avg:0.00} ms, private memory {m0:0.0} -> {m1:0.0} MB");
        }
        return 0;
    }
}
