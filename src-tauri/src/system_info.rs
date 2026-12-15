use serde::{Deserialize, Serialize};
use sysinfo::{Disks, System};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemInfo {
    pub os_name: String,
    pub os_version: String,
    pub cpu_brand: String,
    pub cpu_cores: usize,
    pub total_memory_mb: u64,
    pub available_memory_mb: u64,
    pub total_disk_gb: u64,
    pub available_disk_gb: u64,
    pub is_low_spec: bool,
    pub python_available: bool,
    pub python_version: String,
}

pub fn gather_system_info() -> SystemInfo {
    let mut sys = System::new_all();
    sys.refresh_all();

    let total_memory_bytes = sys.total_memory();
    let available_memory_bytes = sys.available_memory();
    let total_memory_mb = total_memory_bytes / 1024 / 1024;
    let available_memory_mb = available_memory_bytes / 1024 / 1024;

    let cpu_brand = sys
        .cpus()
        .first()
        .map(|cpu| cpu.brand().to_string())
        .unwrap_or_else(|| "CPU Desconocido".to_string());

    let cpu_cores = sys.cpus().len();

    let os_name = System::name().unwrap_or_else(|| "Desconocido".to_string());
    let os_version = System::os_version().unwrap_or_else(|| "N/A".to_string());

    let mut total_disk_gb: u64 = 0;
    let mut available_disk_gb: u64 = 0;
    let disks = Disks::new_with_refreshed_list();
    for disk in disks.list() {
        total_disk_gb += disk.total_space() / 1024 / 1024 / 1024;
        available_disk_gb += disk.available_space() / 1024 / 1024 / 1024;
    }

    let is_low_spec = total_memory_mb < 4096 || cpu_cores <= 2;

    let (python_available, python_version) = check_python();

    SystemInfo {
        os_name,
        os_version,
        cpu_brand,
        cpu_cores,
        total_memory_mb,
        available_memory_mb,
        total_disk_gb,
        available_disk_gb,
        is_low_spec,
        python_available,
        python_version,
    }
}

fn check_python() -> (bool, String) {
    use std::process::Command;

    let candidates = if cfg!(windows) {
        vec!["python", "python3", "py"]
    } else {
        vec!["python3", "python"]
    };

    for cmd in &candidates {
        let mut command = Command::new(cmd);
        command.arg("--version");
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x08000000); // CREATE_NO_WINDOW
        }
        if let Ok(output) = command.output() {
            if output.status.success() {
                let stdout_ver = String::from_utf8_lossy(&output.stdout)
                    .trim()
                    .to_string()
                    .trim_start_matches("Python ")
                    .to_string();
                let stderr_ver = String::from_utf8_lossy(&output.stderr)
                    .trim()
                    .to_string()
                    .trim_start_matches("Python ")
                    .to_string();
                let ver = if !stdout_ver.is_empty() {
                    stdout_ver
                } else if !stderr_ver.is_empty() {
                    stderr_ver
                } else {
                    "Desconocida".to_string()
                };
                return (true, ver);
            }
        }
    }

    (false, "No detectado".to_string())
}

#[allow(dead_code)]
pub fn check_ram_sufficient(required_mb: u64) -> bool {
    let mut sys = System::new_all();
    sys.refresh_memory();
    let available = sys.available_memory() / 1024 / 1024;
    available >= required_mb
}

/// Estado de Python y sus librerias, para la pestana "Requisitos".
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct DependencyReport {
    pub python_found: bool,
    pub python_version: String,
    pub pillow: Option<String>,
    pub ultralytics: Option<String>,
}

/// Pregunta al mismo Python que usara el entrenamiento. Usa find_spec/metadata
/// (no `import`) para no cargar torch: responde en menos de un segundo.
pub fn check_dependencies() -> DependencyReport {
    use std::process::Command;

    let Ok(py) = crate::process::find_python_interpreter() else {
        return DependencyReport::default();
    };
    const SCRIPT: &str = "import sys, importlib.metadata as m\n\
def v(n):\n\
    try: return m.version(n)\n\
    except Exception: return ''\n\
print(sys.version.split()[0]); print(v('pillow')); print(v('ultralytics'))";

    let mut cmd = Command::new(&py);
    cmd.args(["-c", SCRIPT]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    let Ok(out) = cmd.output() else {
        return DependencyReport::default();
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let mut it = text.lines().map(|l| l.trim().to_string());
    let python_version = it.next().unwrap_or_default();
    let non_empty = |s: Option<String>| s.filter(|x| !x.is_empty());
    DependencyReport {
        python_found: !python_version.is_empty(),
        python_version,
        pillow: non_empty(it.next()),
        ultralytics: non_empty(it.next()),
    }
}

/// true si la app corre elevada (administrador). Con UIPI, Windows bloquea el
/// arrastre desde el Explorador hacia una app elevada.
pub fn is_elevated() -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // S-1-16-12288 = nivel de integridad "High" (proceso elevado).
        return std::process::Command::new("whoami")
            .arg("/groups")
            .creation_flags(0x08000000)
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).contains("S-1-16-12288"))
            .unwrap_or(false);
    }
    #[cfg(not(windows))]
    false
}
