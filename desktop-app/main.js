const { app, BrowserWindow, dialog } = require("electron");
const path = require("path");
const { spawn } = require("child_process");
const net = require("net");
const http = require("http");
const fs = require("fs");

const services = [
    { name: "motion", port: 8001 },
    { name: "audio", port: 8002 },
    { name: "emotion", port: 8003 },
    { name: "history", port: 8004 }
];

let ownedProcesses = [];
let mainWindow = null;
let quitting = false;

function getPaths() {
    if (app.isPackaged) {
        return {
            backend: path.join(process.resourcesPath, "backend", "sentinel_backend.exe"),
            dashboard: path.join(process.resourcesPath, "frontend", "combined_dashboard.html")
        };
    }

    const root = path.resolve(__dirname, "..");

    return {
        backend: path.join(root, "dist", "sentinel_backend", "sentinel_backend.exe"),
        dashboard: path.join(root, "frontend", "combined_dashboard.html")
    };
}

function portOpen(port) {
    return new Promise(resolve => {
        const socket = new net.Socket();

        socket.setTimeout(1000);

        socket.once("connect", () => {
            socket.destroy();
            resolve(true);
        });

        socket.once("timeout", () => {
            socket.destroy();
            resolve(false);
        });

        socket.once("error", () => resolve(false));

        socket.connect(port, "127.0.0.1");
    });
}

function apiReady(port) {
    return new Promise(resolve => {
        const req = http.get(`http://127.0.0.1:${port}/`, res => {
            res.resume();
            resolve(res.statusCode < 500);
        });

        req.setTimeout(1500, () => {
            req.destroy();
            resolve(false);
        });

        req.on("error", () => resolve(false));
    });
}

function startService(service, backendPath) {
    return new Promise((resolve, reject) => {
        const child = spawn(
            backendPath,
            [service.name],
            {
                cwd: path.dirname(backendPath),
                windowsHide: true,
                env: {
                    ...process.env,
                    SENTINEL_INSTALLED: "1"
                }
            }
        );

        ownedProcesses.push(child);

        let settled = false;

        child.once("error", error => {
            if (!settled) {
                settled = true;
                reject(error);
            }
        });

        child.once("exit", code => {
            if (!settled) {
                settled = true;
                reject(new Error(`${service.name} backend exited with code ${code}`));
            }
        });

        (async () => {
            for (let i = 0; i < 45; i++) {
                if (quitting) {
                    return;
                }

                if (await apiReady(service.port)) {
                    if (!settled) {
                        settled = true;
                        resolve();
                    }
                    return;
                }

                await new Promise(r => setTimeout(r, 1000));
            }

            if (!settled) {
                settled = true;
                reject(new Error(`${service.name} API failed to start on port ${service.port}`));
            }
        })();
    });
}

async function startAllServices(backendPath) {
    for (const service of services) {
        if (await portOpen(service.port)) {
            throw new Error(
                `Port ${service.port} is already occupied.\n\n` +
                `Please close the previously running API before opening Sentinel AI.`
            );
        }

        await startService(service, backendPath);
    }
}

function createWindow(dashboardPath) {
    mainWindow = new BrowserWindow({
        width: 1440,
        height: 900,
        minWidth: 1100,
        minHeight: 700,
        title: "Sentinel AI",
        backgroundColor: "#0b1020",
        webPreferences: {
            contextIsolation: true,
            nodeIntegration: false
        }
    });

    mainWindow.loadFile(dashboardPath);
    mainWindow.webContents.on("before-input-event", (event, input) => {
    if (input.control && input.type === "keyDown") {
        if (input.key === "+" || input.key === "=") {
            event.preventDefault();
            mainWindow.webContents.setZoomLevel(
                mainWindow.webContents.getZoomLevel() + 0.5
            );
        }

        if (input.key === "-") {
            event.preventDefault();
            mainWindow.webContents.setZoomLevel(
                mainWindow.webContents.getZoomLevel() - 0.5
            );
        }

        if (input.key === "0") {
            event.preventDefault();
            mainWindow.webContents.setZoomLevel(0);
        }
    }
});
    mainWindow.webContents.openDevTools({ mode: 'detach' });

    mainWindow.on("closed", () => {
        mainWindow = null;
    });
}

async function launchApplication() {
    const paths = getPaths();

    if (!fs.existsSync(paths.backend)) {
        throw new Error("Bundled backend executable was not found.");
    }

    if (!fs.existsSync(paths.dashboard)) {
        throw new Error("Dashboard file was not found.");
    }

    await startAllServices(paths.backend);

    if (!quitting) {
        createWindow(paths.dashboard);
    }
}

app.whenReady().then(async () => {
    try {
        await launchApplication();
    } catch (error) {
        dialog.showErrorBox(
            "Sentinel AI Startup Error",
            error.message
        );

        app.quit();
    }
});

app.on("before-quit", () => {
    quitting = true;

    for (const child of ownedProcesses) {
        if (child && !child.killed) {
            child.kill();
        }
    }
});

app.on("window-all-closed", () => {
    app.quit();
});

