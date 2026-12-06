using System.Windows;
using InferenceDemo.ViewModels;
using Microsoft.Win32;

namespace InferenceDemo;

// Code-behind only wires the view model; all logic lives in MainViewModel.
public partial class MainWindow : Window
{
    public MainWindow(MainViewModel viewModel)
    {
        InitializeComponent();
        DataContext = viewModel;
        Closed += (_, _) => viewModel.Dispose();
    }
}

internal sealed class FileDialogService : IFileDialogService
{
    public string? OpenImage()
    {
        var dlg = new OpenFileDialog { Filter = "이미지|*.jpg;*.jpeg;*.png;*.bmp" };
        return dlg.ShowDialog() == true ? dlg.FileName : null;
    }
}
