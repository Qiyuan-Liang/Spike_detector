"""Exercise the Detection Viewer's Save Figure route in every offered format."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/spike-detector-test-mpl')
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from PyQt6 import QtWidgets
from spike_detector.gui import MainWindow, DetectionViewerDialog


class DetectionFigureExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        t = np.arange(7500)/5
        x = 100+np.random.default_rng(42).normal(0, .15, len(t))
        x -= 6*np.exp(-.5*((t-500)/3)**2)
        for p in (600, 800, 1000):
            x -= 2*np.exp(-.5*((t-p)/.35)**2)
        pd.DataFrame({'time_ms': t, 'Cell1': x}).to_csv(root/'trace.csv', index=False)
        self.win = MainWindow()
        self.win.master_folder = str(root)
        self.win.refresh_sessions()
        self.win.run_detection_all()
        self.viewer = DetectionViewerDialog(self.win.data, self.win)

    def tearDown(self):
        self.viewer.close()
        self.win.close()
        self.tmp.cleanup()

    def test_detection_save_svg_pdf_png_and_jpg(self):
        for ext, signature in [('svg', b'<?xml'), ('pdf', b'%PDF'),
                               ('png', b'\x89PNG'), ('jpg', b'\xff\xd8')]:
            with self.subTest(format=ext):
                dest = Path(self.tmp.name)/('detection.'+ext)
                with patch('spike_detector.gui.QFileDialog.getSaveFileName', return_value=(str(dest), '')), \
                     patch('spike_detector.gui.QMessageBox.information') as saved, \
                     patch('spike_detector.gui.QMessageBox.critical') as failed:
                    self.viewer.save_figure()
                failed.assert_not_called()
                saved.assert_called_once()
                self.assertTrue(dest.read_bytes().startswith(signature))
        tree = ET.parse(Path(self.tmp.name)/'detection.svg')
        texts = tree.findall('.//{http://www.w3.org/2000/svg}text')
        self.assertTrue(texts)
        # Math labels retain editable tspans; their symbol fonts may differ.
        self.assertTrue(all('Arial' in node.get('style', '') or
                            node.findall('{http://www.w3.org/2000/svg}tspan')
                            for node in texts))
        self.assertIn('σ', ''.join(tree.getroot().itertext()))
        self.assertEqual(len(self.viewer.canvas.figure.axes), 4)

    def test_cancel_does_not_report_saved_or_error(self):
        with patch('spike_detector.gui.QFileDialog.getSaveFileName', return_value=('', '')), \
             patch('spike_detector.gui.QMessageBox.information') as saved, \
             patch('spike_detector.gui.QMessageBox.critical') as failed:
            self.viewer.save_figure()
        saved.assert_not_called()
        failed.assert_not_called()
