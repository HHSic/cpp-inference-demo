using System.Diagnostics;
using System.Drawing;
using System.Drawing.Imaging;

namespace InferenceDemo;

// Code-only form (no designer file) so the whole UI is visible in one place.
public sealed class MainForm : Form
{
    private readonly TextBox _modelPath = new() { Dock = DockStyle.Fill };
    private readonly Button _loadModel = new() { Text = "모델 로드", AutoSize = true };
    private readonly Button _openImage = new() { Text = "이미지 열기", AutoSize = true, Enabled = false };
    private readonly Button _bench = new() { Text = "반복 100회", AutoSize = true, Enabled = false };
    private readonly PictureBox _picture = new() { Dock = DockStyle.Fill, SizeMode = PictureBoxSizeMode.Zoom, BackColor = Color.Black };
    private readonly ListView _list = new() { Dock = DockStyle.Fill, View = View.Details, FullRowSelect = true };
    private readonly ToolStripStatusLabel _status = new() { Text = "모델을 로드하세요." };

    private InferenceEngine? _engine;
    private Bitmap? _source; // original image, never drawn on

    public MainForm(string? defaultModel)
    {
        Text = "InferenceCore C# 클라이언트 (P/Invoke)";
        Size = new Size(1200, 800);
        _modelPath.Text = defaultModel ?? "";

        var top = new TableLayoutPanel { Dock = DockStyle.Top, AutoSize = true, ColumnCount = 5, Padding = new Padding(6) };
        top.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
        top.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        top.Controls.Add(new Label { Text = "모델(.onnx)", AutoSize = true, Anchor = AnchorStyles.Left });
        top.Controls.Add(_modelPath);
        top.Controls.Add(_loadModel);
        top.Controls.Add(_openImage);
        top.Controls.Add(_bench);

        _list.Columns.Add("클래스", 120);
        _list.Columns.Add("점수", 60);
        _list.Columns.Add("박스 (x, y, w, h)", 200);

        var split = new SplitContainer { Dock = DockStyle.Fill, SplitterDistance = 850 };
        split.Panel1.Controls.Add(_picture);
        split.Panel2.Controls.Add(_list);

        var statusStrip = new StatusStrip();
        statusStrip.Items.Add(_status);

        Controls.Add(split);
        Controls.Add(top);
        Controls.Add(statusStrip);

        _loadModel.Click += (_, _) => LoadModel();
        _openImage.Click += (_, _) => OpenImage();
        _bench.Click += async (_, _) => await RunBenchAsync(100);
        FormClosed += (_, _) => { _engine?.Dispose(); _source?.Dispose(); };
    }

    private void LoadModel()
    {
        try
        {
            _engine?.Dispose();
            var sw = Stopwatch.StartNew();
            _engine = new InferenceEngine(_modelPath.Text);
            _status.Text = $"모델 로드 완료 ({sw.ElapsedMilliseconds} ms)";
            _openImage.Enabled = true;
        }
        catch (Exception ex)
        {
            _engine = null;
            MessageBox.Show(this, ex.Message, "모델 로드 실패", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
    }

    private void OpenImage()
    {
        using var dlg = new OpenFileDialog { Filter = "이미지|*.jpg;*.jpeg;*.png;*.bmp" };
        if (dlg.ShowDialog(this) != DialogResult.OK) return;
        _source?.Dispose();
        _source = ImageIO.Load24bpp(dlg.FileName);
        RunOnce();
        _bench.Enabled = true;
    }

    private void RunOnce()
    {
        if (_engine is null || _source is null) return;
        var overlay = (Bitmap)_source.Clone();
        var result = _engine.Detect(overlay, drawOverlay: true);

        var old = _picture.Image;
        _picture.Image = overlay;
        old?.Dispose();

        _list.BeginUpdate();
        _list.Items.Clear();
        foreach (var d in result.Detections)
        {
            var b = d.Box;
            _list.Items.Add(new ListViewItem(new[] { d.Label, d.Score.ToString("0.00"), $"{b.X:0}, {b.Y:0}, {b.Width:0}, {b.Height:0}" }));
        }
        _list.EndUpdate();

        var t = result.Timing;
        _status.Text = $"{result.Detections.Count}개 검출 | 전처리 {t.PreprocessMs:0.0} ms, 추론 {t.InferenceMs:0.0} ms, " +
                       $"후처리 {t.PostprocessMs:0.00} ms, 합계 {t.TotalMs:0.0} ms";
    }

    private async Task RunBenchAsync(int iterations)
    {
        if (_engine is null || _source is null) return;
        _bench.Enabled = _openImage.Enabled = _loadModel.Enabled = false;
        var engine = _engine;
        using var work = (Bitmap)_source.Clone();
        var (avg, mem0, mem1) = await Task.Run(() => Benchmark.Run(engine, work, iterations));
        _status.Text = $"{iterations}회 평균 {avg:0.0} ms | private memory {mem0:0.0} → {mem1:0.0} MB";
        _bench.Enabled = _openImage.Enabled = _loadModel.Enabled = true;
    }
}

internal static class ImageIO
{
    // Loads any image file into a 24bpp bitmap (memory order B,G,R).
    public static Bitmap Load24bpp(string path)
    {
        using var src = Image.FromFile(path);
        var bmp = new Bitmap(src.Width, src.Height, PixelFormat.Format24bppRgb);
        using var g = Graphics.FromImage(bmp);
        g.DrawImage(src, 0, 0, src.Width, src.Height);
        return bmp;
    }
}

internal static class Benchmark
{
    public static (double avgMs, double privateMbBefore, double privateMbAfter) Run(InferenceEngine engine, Bitmap bmp, int iterations)
    {
        var proc = Process.GetCurrentProcess();
        engine.Detect(bmp, drawOverlay: false); // warm-up
        proc.Refresh();
        double before = proc.PrivateMemorySize64 / 1048576.0;
        double sum = 0;
        for (int i = 0; i < iterations; i++)
            sum += engine.Detect(bmp, drawOverlay: false).Timing.TotalMs;
        proc.Refresh();
        return (sum / iterations, before, proc.PrivateMemorySize64 / 1048576.0);
    }
}
