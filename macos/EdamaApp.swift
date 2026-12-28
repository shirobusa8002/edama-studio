import AppKit
import WebKit
import UniformTypeIdentifiers

@main
final class AppDelegate: NSObject, NSApplicationDelegate, WKNavigationDelegate, WKUIDelegate, WKDownloadDelegate, WKScriptMessageHandler {
    private var window: NSWindow!
    private var webView: WKWebView!
    private var engine: Process?
    private var readyURL: URL?
    private var logURL: URL?
    private var logHandle: FileHandle?
    private var pollTimer: Timer?
    private var port: Int?
    private var isQuitting = false
    private var startupTime = Date()

    static func main() {
        let app = NSApplication.shared
        let delegate = AppDelegate()
        app.delegate = delegate
        app.setActivationPolicy(.regular)
        app.run()
        withExtendedLifetime(delegate) {}
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        makeMenu()
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1280, height: 850),
                          styleMask: [.titled, .closable, .miniaturizable, .resizable],
                          backing: .buffered, defer: false)
        window.title = "Edama Studio"
        window.minSize = NSSize(width: 780, height: 560)
        window.center()
        showMessage("Edama Studio を起動しています…\n初回起動には時間がかかることがあります。")
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        startEngine()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    func applicationWillTerminate(_ notification: Notification) {
        isQuitting = true
        stopEngine()
    }

    private func makeMenu() {
        let menu = NSMenu()
        let application = NSMenuItem()
        menu.addItem(application)
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "Edama Studio について", action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "ログを開く", action: #selector(openLog), keyEquivalent: "")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Edama Studio を終了", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        application.submenu = appMenu
        let edit = NSMenuItem()
        menu.addItem(edit)
        let editMenu = NSMenu(title: "編集")
        editMenu.addItem(withTitle: "取り消す", action: Selector(("undo:")), keyEquivalent: "z")
        editMenu.addItem(withTitle: "やり直す", action: Selector(("redo:")), keyEquivalent: "Z")
        editMenu.addItem(.separator())
        editMenu.addItem(withTitle: "切り取り", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        editMenu.addItem(withTitle: "コピー", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "ペースト", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        editMenu.addItem(withTitle: "すべてを選択", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        edit.submenu = editMenu
        let view = NSMenuItem()
        menu.addItem(view)
        let viewMenu = NSMenu(title: "表示")
        viewMenu.addItem(withTitle: "再読み込み", action: #selector(reload), keyEquivalent: "r")
        view.submenu = viewMenu
        NSApp.mainMenu = menu
    }

    private func showMessage(_ text: String) {
        let label = NSTextField(wrappingLabelWithString: text)
        label.alignment = .center
        label.font = .systemFont(ofSize: 17)
        label.translatesAutoresizingMaskIntoConstraints = false
        let view = NSView()
        view.addSubview(label)
        NSLayoutConstraint.activate([
            label.centerXAnchor.constraint(equalTo: view.centerXAnchor),
            label.centerYAnchor.constraint(equalTo: view.centerYAnchor),
            label.leadingAnchor.constraint(greaterThanOrEqualTo: view.leadingAnchor, constant: 24),
            label.trailingAnchor.constraint(lessThanOrEqualTo: view.trailingAnchor, constant: -24),
        ])
        window.contentView = view
    }

    private func startEngine() {
        do {
            let fm = FileManager.default
            guard let resources = Bundle.main.resourceURL,
                  let library = fm.urls(for: .libraryDirectory, in: .userDomainMask).first else {
                throw AppError.message("アプリの保存先を取得できません。")
            }
            let support = library.appendingPathComponent("Application Support/Edama Studio", isDirectory: true)
            let runtime = support.appendingPathComponent("Runtime", isDirectory: true)
            let work = support.appendingPathComponent("Work", isDirectory: true)
            let logs = library.appendingPathComponent("Logs/Edama Studio", isDirectory: true)
            for directory in [support, runtime, work, logs] {
                try fm.createDirectory(at: directory, withIntermediateDirectories: true,
                                       attributes: [.posixPermissions: 0o700])
            }
            let ready = runtime.appendingPathComponent("\(UUID().uuidString).json")
            readyURL = ready
            let log = logs.appendingPathComponent("engine.log")
            logURL = log
            if let size = (try? fm.attributesOfItem(atPath: log.path)[.size] as? NSNumber)?.intValue, size > 5_000_000 {
                try? fm.removeItem(at: log)
            }
            if !fm.fileExists(atPath: log.path) { fm.createFile(atPath: log.path, contents: nil) }
            let handle = try FileHandle(forWritingTo: log)
            try handle.seekToEnd()
            logHandle = handle
            let executable = resources.appendingPathComponent("engine/edama-engine/edama-engine")
            guard fm.isExecutableFile(atPath: executable.path) else {
                throw AppError.message("推論エンジンがアプリ内に見つかりません。")
            }
            let process = Process()
            process.executableURL = executable
            process.arguments = ["--ready-file", ready.path, "--work-dir", work.path,
                                 "--parent-pid", String(ProcessInfo.processInfo.processIdentifier)]
            process.currentDirectoryURL = work
            var env = ProcessInfo.processInfo.environment
            env["PYTHONUNBUFFERED"] = "1"
            process.environment = env
            process.standardOutput = handle
            process.standardError = handle
            process.terminationHandler = { [weak self] process in
                DispatchQueue.main.async {
                    guard let self = self, !self.isQuitting, self.engine === process else { return }
                    self.stopEngine()
                    self.showFailure("推論エンジンが終了しました（終了コード \(process.terminationStatus)）。")
                }
            }
            try process.run()
            engine = process
            startupTime = Date()
            pollTimer = Timer.scheduledTimer(withTimeInterval: 0.2, repeats: true) { [weak self] _ in
                self?.checkReady()
            }
        } catch {
            showFailure("起動できませんでした: \(error.localizedDescription)")
        }
    }

    private func checkReady() {
        guard let ready = readyURL, let process = engine else { return }
        if let data = try? Data(contentsOf: ready),
           let info = try? JSONDecoder().decode(ReadyInfo.self, from: data),
           info.pid == process.processIdentifier, (1...65535).contains(info.port) {
            pollTimer?.invalidate()
            try? FileManager.default.removeItem(at: ready)
            port = info.port
            showStudio(port: info.port)
        } else if Date().timeIntervalSince(startupTime) > 120 {
            pollTimer?.invalidate()
            stopEngine()
            showFailure("推論エンジンの起動がタイムアウトしました。")
        }
    }

    private func showStudio(port: Int) {
        let config = WKWebViewConfiguration()
        config.userContentController.add(self, name: "edamaClipboard")
        config.userContentController.add(self, name: "edamaGGUF")
        webView = WKWebView(frame: window.contentView?.bounds ?? .zero, configuration: config)
        webView.navigationDelegate = self
        webView.uiDelegate = self
        window.contentView = webView
        webView.load(URLRequest(url: URL(string: "http://127.0.0.1:\(port)/")!))
    }

    private func showFailure(_ message: String) {
        showMessage(message + "\nメニューの「ログを開く」で詳細を確認できます。")
        let alert = NSAlert()
        alert.messageText = "Edama Studio を起動できません"
        alert.informativeText = message
        alert.addButton(withTitle: "ログを開く")
        alert.addButton(withTitle: "閉じる")
        if alert.runModal() == .alertFirstButtonReturn { openLog() }
    }

    private func stopEngine() {
        pollTimer?.invalidate()
        if let process = engine, process.isRunning {
            // The engine creates a process group for itself and its training jobs.
            if kill(-process.processIdentifier, SIGTERM) != 0 {
                kill(process.processIdentifier, SIGTERM)
            }
        }
        engine = nil
        if let ready = readyURL { try? FileManager.default.removeItem(at: ready) }
        try? logHandle?.close()
        logHandle = nil
    }

    @objc private func openLog() {
        if let url = logURL { NSWorkspace.shared.open(url) }
    }

    @objc private func reload() { webView?.reload() }

    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        guard message.frameInfo.isMainFrame,
              message.frameInfo.securityOrigin.host == "127.0.0.1",
              message.frameInfo.securityOrigin.port == port else { return }
        if message.name == "edamaGGUF" {
            let panel = NSOpenPanel()
            panel.allowedContentTypes = [UTType(filenameExtension: "gguf") ?? .data]
            panel.beginSheetModal(for: window) { [weak self] result in
                guard result == .OK, let file = panel.url else { return }
                self?.webView.callAsyncJavaScript("window.selectGGUF(path)", arguments: ["path": file.path],
                                                  in: nil, in: .page, completionHandler: nil)
            }
            return
        }
        guard message.name == "edamaClipboard", let text = message.body as? String, text.utf8.count < 1_000_000 else { return }
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
    }

    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        if action.shouldPerformDownload {
            decisionHandler(.download)
            return
        }
        guard let url = action.request.url else { decisionHandler(.cancel); return }
        if url.scheme == "http", url.host == "127.0.0.1", url.port == port {
            decisionHandler(.allow)
        } else {
            if ["http", "https", "mailto"].contains(url.scheme?.lowercased() ?? "") {
                NSWorkspace.shared.open(url)
            }
            decisionHandler(.cancel)
        }
    }

    func webView(_ webView: WKWebView, navigationAction: WKNavigationAction, didBecome download: WKDownload) {
        download.delegate = self
    }

    func webView(_ webView: WKWebView, navigationResponse: WKNavigationResponse, didBecome download: WKDownload) {
        download.delegate = self
    }

    func download(_ download: WKDownload, decideDestinationUsing response: URLResponse,
                  suggestedFilename: String, completionHandler: @escaping (URL?) -> Void) {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = suggestedFilename
        panel.beginSheetModal(for: window) { result in
            completionHandler(result == .OK ? panel.url : nil)
        }
    }

    func webView(_ webView: WKWebView, runOpenPanelWith parameters: WKOpenPanelParameters,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping ([URL]?) -> Void) {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = parameters.allowsMultipleSelection
        panel.canChooseFiles = true
        panel.canChooseDirectories = parameters.allowsDirectories
        panel.beginSheetModal(for: window) { result in completionHandler(result == .OK ? panel.urls : nil) }
    }
}

private struct ReadyInfo: Decodable {
    let port: Int
    let pid: Int32
}

private enum AppError: LocalizedError {
    case message(String)
    var errorDescription: String? {
        switch self { case .message(let text): return text }
    }
}
