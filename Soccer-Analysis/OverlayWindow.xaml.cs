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
        }

        // 四角形の場所を動かすためのメソッド
        //public void MoveTrackingRect(double x, double y)
        //{
        //    Canvas.SetLeft(trackingRect, x);
        //    Canvas.SetTop(trackingRect, y);
        //}
        private void MenuButton_Click(object sender, RoutedEventArgs e)
        {
            // ボタンの右下にメニューを表示する
            Button btn = sender as Button;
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
    }

}