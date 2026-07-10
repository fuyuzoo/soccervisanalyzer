using System;
using System.Windows;
using System.Windows.Input;
using System.Windows.Media;
using LibVLCSharp.Shared;

namespace Soccer_Analysis
{
    public partial class MainWindow : Window
    {
        private LibVLC _libVLC;
        private LibVLCSharp.Shared.MediaPlayer _mediaPlayer;
        private OverlayWindow _overlay;
        private bool _isProgressVisible = false;

        //スライダー操作制御用
        private bool isUserMovingSlider = false;
        public MainWindow()
        {
            InitializeComponent();
            Core.Initialize();

            // 4K安定再生用設定
            _libVLC = new LibVLC("--avcodec-hw=d3d11va", "--vout=d3d11");
            _mediaPlayer = new LibVLCSharp.Shared.MediaPlayer(_libVLC);
            videoView.MediaPlayer = _mediaPlayer;

            // オーバーレイの表示と同期
            _overlay = new OverlayWindow(this);
            _overlay.Show();      // ここで表示を開始する
            this.LocationChanged += (s, e) => Sync();
            this.SizeChanged += (s, e) => Sync();

            _mediaPlayer.TimeChanged += MediaPlayer_TimeChanged;
            _mediaPlayer.LengthChanged += MediaPlayer_LengthChanged;
        }
        #region 再生コントロール
        private void PlayPause_Click(object sender, RoutedEventArgs e)
        {
            if (_mediaPlayer.Media == null) return;

            if (_mediaPlayer.IsPlaying)
            {
                _mediaPlayer.Pause();
                buttonPath.Data = Geometry.Parse("M 15,10 L 40,25 L 15,40 Z");
            }
            else
            {
                _mediaPlayer.Play();
                buttonPath.Data = Geometry.Parse("M 15,10 L 25,10 L 25,40 L 15,40 Z M 30,10 L 40,10 L 40,40 L 30,40 Z");
            }

        }
        private void Restart_Click(object sender, RoutedEventArgs e)
        {
            _mediaPlayer.Time = 0;
        }

        private void Slider_PreviewMouseLeftButtonDown(object sender, System.Windows.Input.MouseButtonEventArgs e)
        {
            isUserMovingSlider = true;
        }
        private void Slider_PreviewMouseLeftButtonUp(object sender, System.Windows.Input.MouseButtonEventArgs e)
        {
            isUserMovingSlider = false;
            _mediaPlayer.Time = (long)(timelineSlider.Value * 1000);
        }

        private void Slider_ValueChanged(object sender, RoutedPropertyChangedEventArgs<double> e)
        {
            // スライダーをドラッグ中ではなく、プログラム側からの更新なら何もしない（今回はPreviewMouseUpでシークするため）
        }

        private void VideoPlayer_MouseLeftButtonDown(object sender, System.Windows.Input.MouseButtonEventArgs e)
        {
            _mediaPlayer.Pause();
        }
        #endregion

        #region イベントハンドラ
        private void VideoScrollViewer_PreviewMouseWheel(object sender, MouseWheelEventArgs e)
        {
            // 倍率の変更量（0.1ずつ変化）
            double zoomDelta = e.Delta > 0 ? 0.1 : -0.1;

            // 現在の倍率を取得して更新
            double newScale = VideoScaleTransform.ScaleX + zoomDelta;

            // 最小1倍、最大5倍に制限
            if (newScale >= 1.0 && newScale <= 5.0)
            {
                VideoScaleTransform.ScaleX = newScale;
                VideoScaleTransform.ScaleY = newScale;

                e.Handled = true; // スクロールバーの勝手な移動を防ぐ
            }
        }
        private void MediaPlayer_TimeChanged(object ?sender, MediaPlayerTimeChangedEventArgs e)
        {
            Dispatcher.Invoke(() =>
            {
                if (_mediaPlayer == null) return;

                if (!isUserMovingSlider)
                {
                    timelineSlider.Value = e.Time / 1000.0;
                }
                var currentTime = TimeSpan.FromMilliseconds(e.Time);
                var totalTime = TimeSpan.FromMilliseconds(_mediaPlayer.Length);
                timeLabel.Text = $"{currentTime:mm\\:ss} / {totalTime:mm\\:ss}";
            });
        }

        private void MediaPlayer_LengthChanged(object ?sender, MediaPlayerLengthChangedEventArgs e)
        {
            Dispatcher.Invoke(() =>
            {
                timelineSlider.Maximum = e.Length / 1000.0;
            });
        }
        #endregion
        private void Sync()
        {
            _overlay.Left = this.Left;
            _overlay.Top = this.Top;
            _overlay.Width = this.ActualWidth;
            _overlay.Height = this.ActualHeight;
        }

        public void OpenVideoButton_Click(object sender, RoutedEventArgs e)
        {
            var ofd = new Microsoft.Win32.OpenFileDialog();
            if (ofd.ShowDialog() == true)
            {
                _mediaPlayer.Play(new Media(_libVLC, new Uri(ofd.FileName)));

                // 動画選択後、ここで初めてオーバーレイを表示する
                if (!_overlay.IsVisible)
                {
                    _overlay.Show();
                }

                // 自動的に進捗表示を有効化（ボタン操作不要）
                _overlay.ToggleProgressDisplay(true);

                string fileName = System.IO.Path.GetFileNameWithoutExtension(ofd.FileName);
                _overlay.SetName(fileName);
            }
        }

        private void ToggleProgressButton_Click(object sender, RoutedEventArgs e)
        {
            _isProgressVisible = !_isProgressVisible;
            _overlay.ToggleProgressDisplay(_isProgressVisible);
        }

        // 解析側からデータを受け取った際にこれを呼ぶ想定
        public void OnAnalysisResultReceived(string result)
        {
            _overlay.UpdateProgressText(result);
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