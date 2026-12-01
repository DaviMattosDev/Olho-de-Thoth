import json

from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtWidgets import QFileDialog

from olho_de_thoth import analyze_media

VERDICT_LABELS = {
    "ai_provenance": "Credencial verificada declara uso de IA",
    "ai_indications": "Indícios de IA encontrados",
    "inconclusive": "Resultado inconclusivo",
}


class AnalysisWorker(QThread):
    completed = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, path, parent=None):
        super().__init__(parent)
        self.path = path

    def run(self):
        try:
            result = analyze_media(self.path)
        except Exception as error:
            self.failed.emit(str(error))
        else:
            self.completed.emit(result)


class AppController:
    def __init__(self, view):
        self.view = view
        self.path = None
        self.worker = None

        view.analyze_button.setEnabled(False)
        view.select_button.clicked.connect(self.select_media)
        view.analyze_button.clicked.connect(self.start_analysis)
        view.clear_button.clicked.connect(self.clear_analysis)

    def select_media(self):
        path, _ = QFileDialog.getOpenFileName(
            self.view, "Selecionar mídia", "",
            "Imagens e vídeos (*.jpg *.jpeg *.png *.webp *.avif *.gif *.bmp *.tif *.tiff "
            "*.mp4 *.m4v *.mov *.avi *.mkv *.webm);;Todos os arquivos (*)",
        )
        if path:
            self.path = path
            self.view.path_label.setText(path)
            self.view.analyze_button.setEnabled(True)
            self.clear_analysis()

    def start_analysis(self):
        if self.path is None or self.worker is not None:
            return
        self.view.clear_analysis()
        self.view.append_log("Analisando o arquivo selecionado…")
        self.view.progress_bar.setRange(0, 0)
        self.view.select_button.setEnabled(False)
        self.view.analyze_button.setEnabled(False)
        self.view.clear_button.setEnabled(False)

        self.worker = AnalysisWorker(self.path, self.view)
        self.worker.completed.connect(self.show_result)
        self.worker.failed.connect(self.show_error)
        self.worker.finished.connect(self.worker_finished)
        self.worker.start()

    def show_result(self, result):
        self.view.progress_bar.setRange(0, 100)
        self.view.progress_bar.setValue(100)
        self.view.append_log(VERDICT_LABELS[result["verdict"]])
        if result["checks"]["visual"]["status"] == "weights_missing":
            self.view.append_log("Para habilitar a análise visual, execute thoth-download-model.")
        self.view.update_result(json.dumps(result, ensure_ascii=False, indent=2))

    def show_error(self, message):
        self.view.progress_bar.setRange(0, 100)
        self.view.progress_bar.setValue(0)
        self.view.append_log(message)

    def worker_finished(self):
        self.worker.deleteLater()
        self.worker = None
        self.view.select_button.setEnabled(True)
        self.view.analyze_button.setEnabled(True)
        self.view.clear_button.setEnabled(True)

    def wait_for_worker(self):
        if self.worker is not None:
            self.worker.wait()

    def clear_analysis(self):
        self.view.clear_analysis()
        self.view.progress_bar.setValue(0)
