import bpy
import os
import math
import numpy as np

# ==============================================================================
# CONFIGURACIÓN AUTOMÁTICA: N = 5,000 CAPAS + CYCLES GPU + TODOS LOS FRAMES
# ==============================================================================
OUTPUT_DIR = os.path.join(os.path.expanduser("~"), "Downloads", "render")
FILE_PREFIX = "cronica_espectral_la_caja_nadal_ferra_"
IMAGE_FORMAT = "PNG"

# Si es None, usa el rango actual de la escena (scene.frame_start .. scene.frame_end).
# Si pones un entero (ej. 120), fuerza scene.frame_end a ese valor.
FORZAR_FRAME_FIN = None

N_LAYERS = 5000        # 5,000 capas jerárquicas
DIM_STATE = 2          # Dimensión base por capa
K_TENSOR_SUB = 3       # Subespacio acotado para producto tensorial + traza parcial
GRID_W = 24            # Muestreo en frecuencia w
GRID_X = 24            # Muestreo en posición x


def habilitar_cycles_gpu():
    """Activa Cycles en modo GPU (OPTIX, CUDA, HIP, ONEAPI o METAL)."""
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'GPU'

    prefs = bpy.context.preferences.addons.get("cycles")
    if prefs is not None:
        cprefs = prefs.preferences
        for compute_type in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
            try:
                cprefs.compute_device_type = compute_type
                cprefs.refresh_devices()
                gpu_devices = [d for d in cprefs.devices if d.type != 'CPU']
                if gpu_devices:
                    for d in cprefs.devices:
                        d.use = (d.type != 'CPU')
                    break
            except Exception:
                continue


def calcular_axioma_5000_capas(frame_num, n_layers=N_LAYERS):
    """
    Calcula las fórmulas del folio sobre N = 5,000 capas usando solo NumPy:
    1) Jerarquía no conmutativa y síntesis global S
    2) Producto tensorial + traza parcial en subespacio acotado
    3) Convolución en (w, x) y transformada de Fourier 2D
    """
    phase = (frame_num - 1) * 0.15

    # 1. Cadena no conmutativa de N = 5,000 capas
    rho_entrada = np.array([[0.65, 0.25 + 0.1j], [0.25 - 0.1j, 0.35]], dtype=np.complex128)
    rho_salida = rho_entrada.copy()
    S_op = np.eye(DIM_STATE, dtype=np.complex128)

    idx_arr = np.arange(1, n_layers + 1, dtype=np.float64)
    thetas = 0.013 * idx_arr + phase * 0.3
    phis = 0.011 * idx_arr - phase * 0.2

    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)
    cos_p = np.cos(phis)
    sin_p = np.sin(phis)
    sin_tp = np.sin(thetas + phis)
    cos_tp = np.cos(thetas - phis)

    norm_scale = 1.0 / (n_layers ** 0.25)

    for k in range(n_layers):
        E_i = np.array([
            [cos_t[k] + 0.15j * sin_p[k], -0.35 * sin_tp[k]],
            [0.35 * cos_tp[k], sin_t[k] + 0.2j * cos_p[k]]
        ], dtype=np.complex128) * norm_scale

        S_op = E_i @ S_op
        s_norm = np.linalg.norm(S_op)
        if s_norm > 1e6 or s_norm < 1e-6:
            S_op = S_op / (s_norm + 1e-12)

        rho_salida = E_i @ rho_salida @ E_i.conj().T
        tr_tmp = np.trace(rho_salida)
        if abs(tr_tmp) > 1e-12:
            rho_salida = rho_salida / tr_tmp

    # 2. Producto tensorial + traza parcial en subespacio acotado
    rho_locals = []
    for i in range(K_TENSOR_SUB):
        a = 0.5 + 0.35 * math.cos(i + phase)
        b = 0.2 + 0.15j * math.sin(i * 1.3 + phase)
        r_i = np.array([[a, b], [np.conj(b), max(0.1, 1.0 - a)]], dtype=np.complex128)
        r_i /= np.trace(r_i)
        rho_locals.append(r_i)

    rho_tensor = rho_locals[0]
    for r_i in rho_locals[1:]:
        rho_tensor = np.kron(rho_tensor, r_i)

    dim_tot = rho_tensor.shape[0]
    sub_idx = np.arange(dim_tot)
    op_comp = np.diag(np.exp(1j * (0.1 * sub_idx + phase * 0.25)))
    rho_comp = op_comp @ rho_tensor @ op_comp.conj().T

    traced_dim = DIM_STATE ** (K_TENSOR_SUB - 1)
    reshaped = rho_comp.reshape(traced_dim, DIM_STATE, traced_dim, DIM_STATE)
    rho_G = np.einsum("aibj->ij", reshaped)
    tr_G = float(np.real(np.trace(rho_G)))
    if abs(tr_G) > 1e-12:
        rho_G = rho_G / tr_G

    # 3. Convolución en (w, x) y FFT 2D sobre las N = 5,000 capas
    w = np.linspace(-np.pi, np.pi, GRID_W)
    x = np.linspace(-np.pi, np.pi, GRID_X)
    W, X = np.meshgrid(w, x, indexing="ij")

    spec_field = np.zeros((GRID_W, GRID_X), dtype=np.complex128)
    weights = 1.0 / (1.0 + 0.01 * idx_arr)
    w_shifts = 0.2 * np.sin(idx_arr + phase)
    x_shifts = 0.003 * idx_arr

    for k in range(n_layers):
        f_wx = np.sin(0.05 * (k + 1) * W + phase) * np.cos(0.4 * X)
        g_wx = np.exp(-0.5 * ((W - w_shifts[k]) ** 2 + (X - x_shifts[k]) ** 2))
        conv_wx = np.fft.ifft2(np.fft.fft2(f_wx) * np.fft.fft2(g_wx))
        spec_field += weights[k] * conv_wx

    fourier_rho_G = np.fft.fft2(spec_field)
    magnitude = np.abs(fourier_rho_G)
    mag_norm = magnitude / (np.max(magnitude) + 1e-12)

    return {
        "rho_salida_diag": (float(np.real(rho_salida[0, 0])), float(np.real(rho_salida[1, 1]))),
        "S_norm": float(np.linalg.norm(S_op)),
        "rho_G_diag": (float(np.real(rho_G[0, 0])), float(np.real(rho_G[1, 1]))),
        "fft_mean": float(np.mean(mag_norm)),
        "n_layers": n_layers,
    }


def aplicar_axioma_a_escena(metrics):
    """Modula materiales y propiedades personalizadas sin tocar mallas ni jerarquías 3D."""
    scene = bpy.context.scene
    r_out_0, r_out_1 = metrics["rho_salida_diag"]
    r_g_0, _ = metrics["rho_G_diag"]
    fft_mean = metrics["fft_mean"]

    scene["axioma_n_layers"] = metrics["n_layers"]
    scene["axioma_S_norm"] = metrics["S_norm"]
    scene["axioma_rho_G_0"] = r_g_0
    scene["axioma_fft_mean"] = fft_mean

    for mat in bpy.data.materials:
        if not mat.use_nodes or not mat.node_tree:
            continue
        for node in mat.node_tree.nodes:
            if node.type == 'BSDF_PRINCIPLED':
                c_r = min(1.0, max(0.05, 0.35 + 0.65 * abs(r_g_0)))
                c_g = min(1.0, max(0.05, 0.35 + 0.55 * fft_mean))
                c_b = min(1.0, max(0.05, 0.45 + 0.55 * abs(r_out_1)))
                node.inputs["Base Color"].default_value = (c_r, c_g, c_b, 1.0)
                node.inputs["Roughness"].default_value = min(0.95, max(0.05, 0.15 + 0.5 * abs(r_out_0)))
            elif node.type == 'EMISSION':
                node.inputs["Strength"].default_value = max(0.5, 2.0 + 6.0 * fft_mean)


def renderizar_todos_los_frames_automaticamente():
    habilitar_cycles_gpu()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    scene = bpy.context.scene
    scene.render.image_settings.file_format = IMAGE_FORMAT

    if FORZAR_FRAME_FIN is not None:
        scene.frame_end = int(FORZAR_FRAME_FIN)

    frame_inicio = scene.frame_start
    frame_fin = scene.frame_end
    total_frames = max(1, frame_fin - frame_inicio + 1)

    print(f"Iniciando render automático en Cycles GPU: frames {frame_inicio} a {frame_fin} ({total_frames} frames) -> {OUTPUT_DIR}")

    for idx, f in enumerate(range(frame_inicio, frame_fin + 1), start=1):
        scene.frame_set(f)
        metrics = calcular_axioma_5000_capas(frame_num=f, n_layers=N_LAYERS)
        aplicar_axioma_a_escena(metrics)

        ruta_frame = os.path.join(OUTPUT_DIR, f"{FILE_PREFIX}{f:04d}")
        scene.render.filepath = ruta_frame
        bpy.ops.render.render(write_still=True)
        print(f"[{idx}/{total_frames}] Frame {f} guardado en {ruta_frame}.{IMAGE_FORMAT.lower()}")

    scene.render.filepath = os.path.join(OUTPUT_DIR, FILE_PREFIX)
    print(f"Renderizado automático finalizado. Archivos en: {OUTPUT_DIR}")


if __name__ == "__main__":
    renderizar_todos_los_frames_automaticamente()
