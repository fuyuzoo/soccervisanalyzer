using System;
using System.Windows;
using LibVLCSharp.Shared;

namespace Soccer_Analysis
{
    public partial class MainWindow : Window
    {
        private LibVLC _libVLC;
        private MediaPlayer _mediaPlayer;
        private OverlayWindow _overlay;

        public MainWindow()
        {
            InitializeComponent();
            Core.Initialize();

            // 4K安定再生用設定
            _libVLC = new LibVLC("--avcodec-hw=d3d11va", "--vout=d3d11");
            _mediaPlayer = new MediaPlayer(_libVLC);
            videoView.MediaPlayer = _mediaPlayer;

            // オーバーレイの表示と同期
            _overlay = new OverlayWindow();
            _overlay.Show();

            this.LocationChanged += (s, e) => Sync();
            this.SizeChanged += (s, e) => Sync();
        }

        private void Sync()
        {
            _overlay.Left = this.Left;
            _overlay.Top = this.Top;
            _overlay.Width = this.ActualWidth;
            _overlay.Height = this.ActualHeight;
        }

        private void OpenVideoButton_Click(object sender, RoutedEventArgs e)
        {
            var ofd = new Microsoft.Win32.OpenFileDialog();
            if (ofd.ShowDialog() == true)
            {
                _mediaPlayer.Play(new Media(_libVLC, new Uri(ofd.FileName)));
            }
        }

        protected override void OnClosed(EventArgs e)
        {
            _overlay.Close();
            _mediaPlayer.Dispose();
            _libVLC.Dispose();
            base.OnClosed(e);
        }
    }
}