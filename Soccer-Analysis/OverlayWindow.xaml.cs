using System.Windows;
using System.Windows.Controls;

namespace Soccer_Analysis
{
    public partial class OverlayWindow : Window
    {
        public OverlayWindow()
        {
            InitializeComponent();
        }

        // 四角形の場所を動かすためのメソッド
        public void MoveTrackingRect(double x, double y)
        {
            Canvas.SetLeft(trackingRect, x);
            Canvas.SetTop(trackingRect, y);
        }
    }
}