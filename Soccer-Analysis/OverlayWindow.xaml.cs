using System.Windows;
using System.Windows.Controls;

namespace Soccer_Analysis
{
    public partial class OverlayWindow : Window
    {
        private MainWindow _mainWindow;
        public OverlayWindow(MainWindow mainWindow)
        {
            InitializeComponent();
            _mainWindow = mainWindow;
            // UI（XAML）の読み込み
            // ウィンドウ表示時に矩形を中央に配置する処理を予約
            this.Loaded += (s, e) => CenterTrackingRect();
        }

        private void CenterTrackingRect()
        {
            // 現在のウィンドウサイズから矩形のサイズを引いて中央座標を計算
            double x = (this.ActualWidth - trackingRect.Width) / 2;
            double y = (this.ActualHeight - trackingRect.Height) / 2;
            MoveTrackingRect(x, y); // 計算した座標へ移動
        }

        // 矩形とネームタグの座標を更新する共通メソッド
        public void MoveTrackingRect(double x, double y)
        {
            Canvas.SetLeft(trackingRect, x); // 矩形の横位置設定
            Canvas.SetTop(trackingRect, y);  // 矩形の縦位置設定

            // ネームタグを矩形の上端（y - 25）に配置
            Canvas.SetLeft(nameTag, x);
            Canvas.SetTop(nameTag, y - 25);
        }
        
        private void MenuButton_Click(object sender, RoutedEventArgs e)
        {
            // ボタンの右下にメニューを表示する
            Button ?btn = sender as Button;
            if (btn != null)
            {
                btn.ContextMenu.PlacementTarget = btn;
                btn.ContextMenu.Placement = System.Windows.Controls.Primitives.PlacementMode.Bottom;
                btn.ContextMenu.IsOpen = true;
            }
        }

        private void Exit_Click(object sender, RoutedEventArgs e)
        {
            // アプリを終了するなどの処理
            _mainWindow.Close();
        }
        private void OpenVideoButton_Click(object sender, RoutedEventArgs e)
        {
            // メインウィンドウに動画選択を依頼するなどの処理
            // MainWindow インスタンスを保持している場合：
            _mainWindow.OpenVideoButton_Click(sender, e);

            // または、イベントやデリゲートを使ってメインウィンドウに通知する
        }


        // 外部からネームタグの文字を変更するための公開メソッド
        public void SetName(string name) => nameTag.Text = name;

        // 追加：進捗表示の切り替え
        public void ToggleProgressDisplay(bool isVisible)
        {
            progressBorder.Visibility = isVisible ? Visibility.Visible : Visibility.Collapsed;
        }

        // 追加：解析テキストの更新
        public void UpdateProgressText(string text)
        {
            progressText.Text = text;
            
        }
    }

}