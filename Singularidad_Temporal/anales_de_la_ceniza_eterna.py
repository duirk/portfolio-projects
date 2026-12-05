import pygame
import numpy as np
import math
import sys
import os
import threading

import torch
import torch.nn as nn
from safetensors.torch import save_file

try:
    import cv2
    TIENE_CV2 = True
except ImportError:
    TIENE_CV2 = False

try:
    import tkinter as tk
    from tkinter import filedialog
    TIENE_TK = True
except ImportError:
    TIENE_TK = False


# --- CONFIGURACIÓN ---
ANCHO, ALTO = 1160, 720
FPS = 60
RUTA_SALIDA_SAFETENSORS = "resultado.safetensors"
DISPOSITIVO = torch.device("cuda" if torch.cuda.is_available() else "cpu")

pygame.init()
pantalla = pygame.display.set_mode((ANCHO, ALTO))
pygame.display.set_caption("Matrix 3D + Entrenamiento Torch MP4 -> resultado.safetensors")
reloj = pygame.time.Clock()
fuente = pygame.font.SysFont("Consolas", 15)
fuente_btn = pygame.font.SysFont("Consolas", 15, bold=True)


# --- MODELO TORCH PARA ENTRENAR EL MP4 COMPLETO ---
class RedVideoMatrix(nn.Module):
    """
    Red neuronal ligera en PyTorch que aprende la representación espacio-temporal
    (coordenadas normalizadas x, y y fase temporal t) de todos los fotogramas del MP4.
    """
    def __init__(self, ocultas=96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, ocultas),
            nn.SiLU(),
            nn.Linear(ocultas, ocultas),
            nn.SiLU(),
            nn.Linear(ocultas, ocultas),
            nn.SiLU(),
            nn.Linear(ocultas, 3),
            nn.Sigmoid(),
        )

    def forward(self, coords_t):
        return self.net(coords_t)


class EntrenadorMP4Matrix:
    def __init__(self):
        self.frames_tensor = None     # [N, H, W, 3] en [0, 1]
        self.num_frames = 0
        self.ruta_video = None
        self.estado = "Sin MP4 cargado"
        self.entrenando = False
        self.progreso_epoca = 0.0     # 0.0 a 1.0
        self.epoca_actual = 0
        self.epocas_totales = 12
        self.loss_actual = 0.0
        self.modelo = RedVideoMatrix(ocultas=96).to(DISPOSITIVO)
        self.optimizador = torch.optim.Adam(self.modelo.parameters(), lr=2e-3)
        self.criterio = nn.MSELoss()
        self.guardado_ok = False
        self._coords_base = None
        self._colores_base = None
        self._epoca_idx = 0
        self._frame_idx = 0

    def cargar_mp4(self, ruta):
        if not ruta or not os.path.exists(ruta):
            self.estado = "Archivo no encontrado"
            return

        if not TIENE_CV2:
            self.estado = "Instala opencv-python para leer MP4"
            return

        cap = cv2.VideoCapture(ruta)
        frames = []
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frame_small = cv2.resize(frame_rgb, (64, 48), interpolation=cv2.INTER_AREA)
            frames.append(frame_small.astype(np.float32) / 255.0)
        cap.release()

        if not frames:
            self.estado = "No se pudieron leer fotogramas del MP4"
            return

        arr = np.stack(frames, axis=0)  # [N, H, W, 3]
        self.frames_tensor = torch.from_numpy(arr).to(DISPOSITIVO)
        self.num_frames = arr.shape[0]
        self.ruta_video = os.path.basename(ruta)

        _, h, w, _ = self.frames_tensor.shape
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=DISPOSITIVO),
            torch.linspace(-1.0, 1.0, w, device=DISPOSITIVO),
            indexing="ij",
        )
        self._coords_base = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)  # [P, 2]
        self._colores_base = self.frames_tensor.reshape(self.num_frames, -1, 3)      # [N, P, 3]

        self.modelo = RedVideoMatrix(ocultas=96).to(DISPOSITIVO)
        self.optimizador = torch.optim.Adam(self.modelo.parameters(), lr=2e-3)
        self._epoca_idx = 0
        self._frame_idx = 0
        self.epoca_actual = 0
        self.progreso_epoca = 0.0
        self.loss_actual = 0.0
        self.guardado_ok = False
        self.entrenando = True
        self.estado = f"Entrenando {self.ruta_video} ({self.num_frames} frames)"

    def paso_entrenamiento(self, pasos_por_tick):
        """
        Ejecuta pasos de entrenamiento en Torch a una velocidad proporcional
        a la velocidad de la matrix y su dilatación temporal.
        """
        if not self.entrenando or self.frames_tensor is None or self.num_frames == 0:
            return

        pasos = max(1, int(pasos_por_tick))
        for _ in range(pasos):
            if self._epoca_idx >= self.epocas_totales:
                self.entrenando = False
                self.progreso_epoca = 1.0
                self.guardar_safetensors()
                break

            t_norm = (self._frame_idx / max(1, self.num_frames - 1)) * 2.0 - 1.0
            t_col = torch.full((self._coords_base.shape[0], 1), t_norm, device=DISPOSITIVO)
            entrada = torch.cat([self._coords_base, t_col], dim=-1)
            objetivo = self._colores_base[self._frame_idx]

            self.optimizador.zero_grad()
            pred = self.modelo(entrada)
            loss = self.criterio(pred, objetivo)
            loss.backward()
            self.optimizador.step()

            self.loss_actual = float(loss.item())
            self._frame_idx += 1

            if self._frame_idx >= self.num_frames:
                self._frame_idx = 0
                self._epoca_idx += 1
                self.epoca_actual = self._epoca_idx

            total_pasos = max(1, self.epocas_totales * self.num_frames)
            hechos = self._epoca_idx * self.num_frames + self._frame_idx
            self.progreso_epoca = min(1.0, hechos / total_pasos)

    def guardar_safetensors(self):
        """Genera la secuencia aprendida completa y guarda pesos + frames en resultado.safetensors."""
        if self.frames_tensor is None:
            return

        self.modelo.eval()
        reconstruidos = []
        with torch.no_grad():
            for idx in range(self.num_frames):
                t_norm = (idx / max(1, self.num_frames - 1)) * 2.0 - 1.0
                t_col = torch.full((self._coords_base.shape[0], 1), t_norm, device=DISPOSITIVO)
                entrada = torch.cat([self._coords_base, t_col], dim=-1)
                pred = self.modelo(entrada).reshape(1, 48, 64, 3).permute(0, 3, 1, 2)  # [1, 3, H, W]
                reconstruidos.append(pred.cpu())

        tensor_entrenado = torch.cat(reconstruidos, dim=0)  # [N, 3, 48, 64]
        diccionario_pesos = {
            f"model.{k}": v.detach().cpu().contiguous()
            for k, v in self.modelo.state_dict().items()
        }
        diccionario_pesos["mp4_entrenado"] = tensor_entrenado.contiguous()
        diccionario_pesos["mp4_original"] = self.frames_tensor.permute(0, 3, 1, 2).detach().cpu().contiguous()

        save_file(diccionario_pesos, RUTA_SALIDA_SAFETENSORS)
        self.guardado_ok = True
        self.estado = f"Guardado {RUTA_SALIDA_SAFETENSORS} ({self.num_frames} frames)"
        self.modelo.train()


def seleccionar_archivo_mp4(entrenador):
    def _abrir():
        if not TIENE_TK:
            entrenador.estado = "Tkinter no disponible para diálogo"
            return
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        ruta = filedialog.askopenfilename(
            title="Seleccionar archivo MP4",
            filetypes=[("Archivos MP4", "*.mp4"), ("Todos los archivos", "*.*")],
        )
        root.destroy()
        if ruta:
            entrenador.cargar_mp4(ruta)

    threading.Thread(target=_abrir, daemon=True).start()


# --- GEOMETRÍA 3D Y SINGULARIDAD ---
def deformar_punto_3d(x, y, z, sx, sy, sz, rs, gamma, tiempo):
    dx = (x - sx) * gamma
    dy = y - sy
    dz = z - sz
    r = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-4

    atraccion = (rs * 3.2) / (r + 1.8)
    remolino = (rs * 1.4) / (r + 2.5)

    nx = x - atraccion * (dx / r) - remolino * (dz / r)
    ny = y - atraccion * (dy / r) * 0.45
    nz = z - atraccion * (dz / r) + remolino * (dx / r)

    dilatacion_t = max(0.15, min(1.0, (r - rs * 0.6) / (r + 2.2)))
    horizonte = rs * 1.35
    luz = max(0.0, min(1.0, (r - horizonte * 0.35) / max(0.25, horizonte)))
    redshift = max(0.25, min(1.0, 1.0 - (rs * 1.2) / (r + 2.0)))

    return nx, ny, nz, luz, redshift, dilatacion_t


def aplicar_color_relativista(color, luz, redshift):
    r, g, b = color
    return (
        int(max(0, min(255, r * luz))),
        int(max(0, min(255, g * luz * redshift))),
        int(max(0, min(255, b * luz * (redshift ** 1.25)))),
    )


class Camara3D:
    def __init__(self):
        self.pos = np.array([0.0, 4.2, -11.5], dtype=np.float32)
        self.yaw = 0.0
        self.pitch = 0.22
        self.fov = 680.0

    def proyectar(self, x, y, z):
        dx = x - self.pos[0]
        dy = y - self.pos[1]
        dz = z - self.pos[2]

        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        x1 = dx * cy - dz * sy
        z1 = dx * sy + dz * cy

        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        y2 = dy * cp - z1 * sp
        z2 = dy * sp + z1 * cp

        if z2 <= 0.35:
            return None
        inv_z = self.fov / z2
        return (ANCHO * 0.5 + x1 * inv_z, ALTO * 0.52 - y2 * inv_z, z2)


class EdificioTienda3D:
    def __init__(self, x, z, ancho, alto, prof, es_tienda, rng):
        self.x = x
        self.z = z
        self.ancho = ancho
        self.alto = alto
        self.prof = prof
        self.es_tienda = es_tienda

        if es_tienda:
            self.color_muro = (int(rng.integers(145, 220)), int(rng.integers(95, 165)), int(rng.integers(75, 130)))
            self.color_toldo = (int(rng.integers(150, 235)), int(rng.integers(55, 130)), int(rng.integers(55, 140)))
            self.color_vitrina = (int(rng.integers(210, 255)), int(rng.integers(185, 235)), int(rng.integers(110, 185)))
        else:
            base = int(rng.integers(95, 175))
            self.color_muro = (min(230, base + 15), min(220, base + 5), min(215, base - 5))
            self.color_toldo = (90, 95, 110)
            self.color_vitrina = (140, 185, 230)

        self.color_techo = (int(rng.integers(55, 110)), int(rng.integers(55, 110)), int(rng.integers(65, 120)))
        self.filas_ventanas = max(2, int(alto / 1.55))
        self.cols_ventanas = max(2, int(ancho / 1.35))
        self.luces_encendidas = rng.random((self.filas_ventanas, self.cols_ventanas)) < 0.55


class PeatonAntorcha3D:
    def __init__(self, x, z, dir_x, rng):
        self.x = x
        self.z = z
        self.dir_x = dir_x
        self.vel = float(rng.uniform(1.4, 2.8)) * dir_x
        self.fase_paso = float(rng.uniform(0, math.tau))
        self.fase_llama = float(rng.uniform(0, math.tau))
        self.color_ropa = (int(rng.integers(60, 215)), int(rng.integers(60, 195)), int(rng.integers(60, 215)))


class Ave3D:
    def __init__(self, x, y, z, rng):
        self.x = x
        self.y = y
        self.z = z
        self.vx = float(rng.uniform(-4.5, -1.8))
        self.vy = float(rng.uniform(-0.5, 0.5))
        self.vz = float(rng.uniform(-1.5, 1.5))
        self.fase_ala = float(rng.uniform(0, math.tau))


class MundoCalle3D:
    def __init__(self, semilla=100):
        self.rng = np.random.default_rng(semilla)
        self.semilla_actual = semilla
        self.estructuras = []
        self.peatones = []
        self.aves = []
        self.x_generacion = -18.0
        self.poblar_inicial()

    def generar_bloque_en(self, x_pos):
        for lado_z in (-6.4, -10.2):
            if self.rng.random() < 0.92:
                ancho = float(self.rng.uniform(2.8, 5.2))
                prof = float(self.rng.uniform(2.4, 3.6))
                es_tienda = (lado_z > -7.5) and (self.rng.random() < 0.65)
                alto = float(self.rng.uniform(2.6, 4.2)) if es_tienda else float(self.rng.uniform(4.5, 9.5))
                self.estructuras.append(
                    EdificioTienda3D(
                        x=x_pos + float(self.rng.uniform(-0.4, 0.4)),
                        z=lado_z + float(self.rng.uniform(-0.3, 0.3)),
                        ancho=ancho, alto=alto, prof=prof, es_tienda=es_tienda, rng=self.rng,
                    )
                )

        if self.rng.random() < 0.9:
            self.estructuras.append(
                EdificioTienda3D(
                    x=x_pos + float(self.rng.uniform(-0.4, 0.4)),
                    z=5.8 + float(self.rng.uniform(-0.3, 0.3)),
                    ancho=float(self.rng.uniform(3.2, 5.6)),
                    alto=float(self.rng.uniform(4.2, 9.0)),
                    prof=float(self.rng.uniform(2.8, 4.2)),
                    es_tienda=self.rng.random() < 0.35,
                    rng=self.rng,
                )
            )

        if self.rng.random() < 0.65:
            self.peatones.append(PeatonAntorcha3D(x_pos, float(self.rng.choice([-4.3, 3.8])), float(self.rng.choice([-1.0, 1.0])), self.rng))

        if self.rng.random() < 0.55:
            self.aves.append(Ave3D(x_pos, float(self.rng.uniform(6.5, 12.5)), float(self.rng.uniform(-6.0, 7.0)), self.rng))

    def poblar_inicial(self):
        while self.x_generacion < 24.0:
            self.generar_bloque_en(self.x_generacion)
            self.x_generacion += 3.6
            self.semilla_actual += 1

    def actualizar(self, dt, vel_flujo, sx, sy, sz, rs, gamma, tiempo):
        desplazamiento_x = -vel_flujo * dt
        for ed in self.estructuras:
            ed.x += desplazamiento_x

        for p in self.peatones:
            _, _, _, _, _, dil_t = deformar_punto_3d(p.x, 0.4, p.z, sx, sy, sz, rs, gamma, tiempo)
            p.x += desplazamiento_x + p.vel * dt * dil_t
            p.fase_paso += dt * 7.5 * dil_t
            p.fase_llama += dt * 18.0 * dil_t

        for a in self.aves:
            _, _, _, _, _, dil_t = deformar_punto_3d(a.x, a.y, a.z, sx, sy, sz, rs, gamma, tiempo)
            a.x += desplazamiento_x + a.vx * dt * dil_t
            a.y += (a.vy + math.sin(a.fase_ala * 0.4) * 0.8) * dt * dil_t
            a.z += a.vz * dt * dil_t
            a.fase_ala += dt * 11.0 * dil_t
            a.y = max(4.5, min(14.0, a.y))

        limite_izq = -20.0
        self.estructuras = [e for e in self.estructuras if e.x + e.ancho > limite_izq]
        self.peatones = [p for p in self.peatones if p.x > limite_izq]
        self.aves = [a for a in self.aves if a.x > limite_izq]

        max_x_actual = max([e.x for e in self.estructuras], default=18.0)
        while max_x_actual < 22.0:
            max_x_actual += 3.6
            self.generar_bloque_en(max_x_actual)
            self.semilla_actual += 1


def dibujar_poligono_3d(pantalla, camara, puntos_3d, color, sx, sy, sz, rs, gamma, tiempo, borde=None):
    proy, luces, redshifts = [], [], []
    z_prom = 0.0
    for px, py, pz in puntos_3d:
        dx_p, dy_p, dz_p, luz, red, _ = deformar_punto_3d(px, py, pz, sx, sy, sz, rs, gamma, tiempo)
        p2d = camara.proyectar(dx_p, dy_p, dz_p)
        if p2d is None:
            return
        proy.append((p2d[0], p2d[1]))
        z_prom += p2d[2]
        luces.append(luz)
        redshifts.append(red)

    z_prom /= len(puntos_3d)
    col_final = aplicar_color_relativista(color, sum(luces) / len(luces), sum(redshifts) / len(redshifts))
    pygame.draw.polygon(pantalla, col_final, proy)
    if borde is not None and z_prom < 24.0:
        col_borde = aplicar_color_relativista(borde, sum(luces) / len(luces), sum(redshifts) / len(redshifts))
        pygame.draw.polygon(pantalla, col_borde, proy, 1)


def renderizar_mapa_3d(pantalla, camara, mundo, sx, sy, sz, rs, gamma, tiempo):
    for y in range(0, ALTO, 4):
        t = y / ALTO
        pygame.draw.rect(pantalla, (int(22 * (1 - t) + 75 * t), int(34 * (1 - t) + 115 * t), int(68 * (1 - t) + 165 * t)), (0, y, ANCHO, 4))

    for i in range(26):
        x0 = -19.0 + i * 1.6
        x1 = x0 + 1.6
        es_marca = (i % 2 == 0)
        dibujar_poligono_3d(pantalla, camara, [(x0, 0.0, -3.6), (x1, 0.0, -3.6), (x1, 0.0, 2.6), (x0, 0.0, 2.6)], (52, 56, 66) if es_marca else (46, 50, 58), sx, sy, sz, rs, gamma, tiempo)
        if es_marca:
            dibujar_poligono_3d(pantalla, camara, [(x0 + 0.25, 0.02, -0.55), (x1 - 0.25, 0.02, -0.55), (x1 - 0.25, 0.02, -0.25), (x0 + 0.25, 0.02, -0.25)], (235, 210, 95), sx, sy, sz, rs, gamma, tiempo)
        col_acera = (128, 124, 118) if es_marca else (118, 114, 108)
        dibujar_poligono_3d(pantalla, camara, [(x0, 0.14, -12.0), (x1, 0.14, -12.0), (x1, 0.14, -3.6), (x0, 0.14, -3.6)], col_acera, sx, sy, sz, rs, gamma, tiempo)
        dibujar_poligono_3d(pantalla, camara, [(x0, 0.14, 2.6), (x1, 0.14, 2.6), (x1, 0.14, 11.0), (x0, 0.14, 11.0)], col_acera, sx, sy, sz, rs, gamma, tiempo)

    items = []
    for ed in mundo.estructuras:
        dx_m, dy_m, dz_m, _, _, _ = deformar_punto_3d(ed.x, ed.alto * 0.5, ed.z, sx, sy, sz, rs, gamma, tiempo)
        p = camara.proyectar(dx_m, dy_m, dz_m)
        if p:
            items.append((p[2], "edificio", ed))
    for pe in mundo.peatones:
        dx_p, dy_p, dz_p, _, _, _ = deformar_punto_3d(pe.x, 0.8, pe.z, sx, sy, sz, rs, gamma, tiempo)
        p = camara.proyectar(dx_p, dy_p, dz_p)
        if p:
            items.append((p[2], "peaton", pe))
    for av in mundo.aves:
        dx_a, dy_a, dz_a, _, _, _ = deformar_punto_3d(av.x, av.y, av.z, sx, sy, sz, rs, gamma, tiempo)
        p = camara.proyectar(dx_a, dy_a, dz_a)
        if p:
            items.append((p[2], "ave", av))

    items.sort(key=lambda it: it[0], reverse=True)

    for _, tipo, obj in items:
        if tipo == "edificio":
            x0, x1 = obj.x - obj.ancho * 0.5, obj.x + obj.ancho * 0.5
            z0, z1 = obj.z - obj.prof * 0.5, obj.z + obj.prof * 0.5
            y0, y1 = 0.14, 0.14 + obj.alto
            if camara.pos[2] < z0:
                dibujar_poligono_3d(pantalla, camara, [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)], obj.color_muro, sx, sy, sz, rs, gamma, tiempo, borde=(35, 35, 42))
                if obj.es_tienda:
                    dibujar_poligono_3d(pantalla, camara, [(x0 + 0.35, y0 + 0.25, z0 - 0.02), (x1 - 0.35, y0 + 0.25, z0 - 0.02), (x1 - 0.35, y0 + 1.55, z0 - 0.02), (x0 + 0.35, y0 + 1.55, z0 - 0.02)], obj.color_vitrina, sx, sy, sz, rs, gamma, tiempo)
                    dibujar_poligono_3d(pantalla, camara, [(x0 + 0.15, y0 + 1.55, z0 - 0.55), (x1 - 0.15, y0 + 1.55, z0 - 0.55), (x1 - 0.15, y0 + 1.95, z0), (x0 + 0.15, y0 + 1.95, z0)], obj.color_toldo, sx, sy, sz, rs, gamma, tiempo)
            dibujar_poligono_3d(pantalla, camara, [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)], obj.color_techo, sx, sy, sz, rs, gamma, tiempo, borde=(30, 30, 38))
        elif tipo == "peaton":
            zancada = math.sin(obj.fase_paso) * 0.22
            p_cab = deformar_punto_3d(obj.x, 1.55, obj.z, sx, sy, sz, rs, gamma, tiempo)
            p_hom = deformar_punto_3d(obj.x, 1.25, obj.z, sx, sy, sz, rs, gamma, tiempo)
            p_cad = deformar_punto_3d(obj.x, 0.72, obj.z, sx, sy, sz, rs, gamma, tiempo)
            p_p1 = deformar_punto_3d(obj.x + zancada, 0.14, obj.z, sx, sy, sz, rs, gamma, tiempo)
            p_p2 = deformar_punto_3d(obj.x - zancada, 0.14, obj.z, sx, sy, sz, rs, gamma, tiempo)
            p_ant = deformar_punto_3d(obj.x + obj.dir_x * 0.45, 1.35, obj.z + 0.15, sx, sy, sz, rs, gamma, tiempo)
            c_cab, c_hom, c_cad, c_p1, c_p2, c_ant = (camara.proyectar(*pt[:3]) for pt in (p_cab, p_hom, p_cad, p_p1, p_p2, p_ant))
            if all(pt is not None for pt in (c_cab, c_hom, c_cad, c_p1, c_p2, c_ant)):
                g = max(2, int(26 / c_hom[2]))
                pygame.draw.line(pantalla, (35, 35, 45), (c_cad[0], c_cad[1]), (c_p1[0], c_p1[1]), g)
                pygame.draw.line(pantalla, (35, 35, 45), (c_cad[0], c_cad[1]), (c_p2[0], c_p2[1]), g)
                pygame.draw.line(pantalla, aplicar_color_relativista(obj.color_ropa, p_hom[3], p_hom[4]), (c_cad[0], c_cad[1]), (c_hom[0], c_hom[1]), max(3, int(g * 1.3)))
                pygame.draw.circle(pantalla, aplicar_color_relativista((235, 195, 160), p_cab[3], p_cab[4]), (int(c_cab[0]), int(c_cab[1])), max(2, int(13 / c_cab[2])))
                pygame.draw.line(pantalla, (95, 58, 28), (c_hom[0], c_hom[1]), (c_ant[0], c_ant[1]), max(1, g // 2))
                radio_l = max(3, int((28 * (0.8 + 0.2 * math.sin(obj.fase_llama))) / c_ant[2]))
                pygame.draw.circle(pantalla, aplicar_color_relativista((255, 185, 65), p_ant[3], p_ant[4]), (int(c_ant[0]), int(c_ant[1])), radio_l)
        elif tipo == "ave":
            ala = math.sin(obj.fase_ala) * 0.45
            p_c = deformar_punto_3d(obj.x, obj.y, obj.z, sx, sy, sz, rs, gamma, tiempo)
            p_i = deformar_punto_3d(obj.x, obj.y + ala, obj.z - 0.55, sx, sy, sz, rs, gamma, tiempo)
            p_d = deformar_punto_3d(obj.x, obj.y + ala, obj.z + 0.55, sx, sy, sz, rs, gamma, tiempo)
            c_c, c_i, c_d = camara.proyectar(*p_c[:3]), camara.proyectar(*p_i[:3]), camara.proyectar(*p_d[:3])
            if c_c and c_i and c_d:
                col_a = aplicar_color_relativista((25, 28, 38), p_c[3], p_c[4])
                g = max(1, int(12 / c_c[2]))
                pygame.draw.line(pantalla, col_a, (c_i[0], c_i[1]), (c_c[0], c_c[1]), g)
                pygame.draw.line(pantalla, col_a, (c_c[0], c_c[1]), (c_d[0], c_d[1]), g)


# --- INICIALIZACIÓN ---
camara = Camara3D()
mundo = MundoCalle3D(semilla=100)
entrenador = EntrenadorMP4Matrix()
boton_mp4 = pygame.Rect(ANCHO - 210, 14, 190, 34)

vel_flujo = 4.2
rs = 1.6
velocidad_v = 0.25
tiempo = 0.0

ejecutando = True
while ejecutando:
    dt = min(reloj.tick(FPS) / 1000.0, 0.05)
    tiempo += dt

    for evento in pygame.event.get():
        if evento.type == pygame.QUIT:
            ejecutando = False
        elif evento.type == pygame.MOUSEBUTTONDOWN and evento.button == 1:
            if boton_mp4.collidepoint(evento.pos):
                seleccionar_archivo_mp4(entrenador)
        elif evento.type == pygame.KEYDOWN and evento.key == pygame.K_r:
            camara.pos = np.array([0.0, 4.2, -11.5], dtype=np.float32)
            camara.yaw, camara.pitch = 0.0, 0.22
            vel_flujo, rs, velocidad_v = 4.2, 1.6, 0.25

    teclas = pygame.key.get_pressed()
    if teclas[pygame.K_RIGHT]: vel_flujo = min(14.0, vel_flujo + 8.0 * dt)
    if teclas[pygame.K_LEFT]:  vel_flujo = max(0.0, vel_flujo - 8.0 * dt)
    if teclas[pygame.K_UP]:    camara.pitch = min(0.75, camara.pitch + 0.8 * dt)
    if teclas[pygame.K_DOWN]:  camara.pitch = max(-0.15, camara.pitch - 0.8 * dt)
    if teclas[pygame.K_q]:     camara.yaw -= 0.9 * dt
    if teclas[pygame.K_e]:     camara.yaw += 0.9 * dt
    if teclas[pygame.K_w]:     rs = min(4.5, rs + 1.5 * dt)
    if teclas[pygame.K_s]:     rs = max(0.2, rs - 1.5 * dt)
    if teclas[pygame.K_d]:     velocidad_v = min(0.92, velocidad_v + 0.5 * dt)
    if teclas[pygame.K_a]:     velocidad_v = max(0.0, velocidad_v - 0.5 * dt)

    sx = -6.5 + 0.8 * math.sin(tiempo * 0.7)
    sy = 2.6 + 0.4 * math.cos(tiempo * 0.9)
    sz = -1.5
    gamma = 1.0 / math.sqrt(max(1e-4, 1.0 - velocidad_v ** 2))

    # Dilatación temporal en la posición de la singularidad
    _, _, _, _, _, dil_matrix = deformar_punto_3d(sx, sy, sz, sx, sy, sz, rs, gamma, tiempo)

    mundo.actualizar(dt, vel_flujo, sx, sy, sz, rs, gamma, tiempo)
    renderizar_mapa_3d(pantalla, camara, mundo, sx, sy, sz, rs, gamma, tiempo)

    # Entrenar en Torch a la velocidad de la matrix (escalada por vel_flujo y dilatación temporal)
    ritmo_entrenamiento = max(1.0, (vel_flujo / 2.2) * (0.4 + dil_matrix))
    entrenador.paso_entrenamiento(ritmo_entrenamiento)

    # Dibujar botón Cargar MP4
    mouse_pos = pygame.mouse.get_pos()
    hover = boton_mp4.collidepoint(mouse_pos)
    pygame.draw.rect(pantalla, (45, 130, 210) if hover else (30, 95, 165), boton_mp4, border_radius=6)
    pygame.draw.rect(pantalla, (180, 220, 255), boton_mp4, width=2, border_radius=6)
    txt_btn = fuente_btn.render("CARGAR MP4", True, (255, 255, 255))
    pantalla.blit(txt_btn, (boton_mp4.x + (boton_mp4.width - txt_btn.get_width()) // 2, boton_mp4.y + (boton_mp4.height - txt_btn.get_height()) // 2))

    # HUD
    lineas = [
        f"FPS: {int(reloj.get_fps())} | Matrix Vel: {vel_flujo:.1f} u/s | Rs: {rs:.2f} | v/c: {velocidad_v:.2f}",
        f"Torch MP4: {entrenador.estado} | Epoca {entrenador.epoca_actual}/{entrenador.epocas_totales} ({entrenador.progreso_epoca*100:.0f}%) | Loss: {entrenador.loss_actual:.4f}",
    ]
    for i, txt in enumerate(lineas):
        surf_txt = fuente.render(txt, True, (240, 248, 255))
        pygame.draw.rect(pantalla, (10, 12, 18), (12, 10 + i * 22, surf_txt.get_width() + 10, 20))
        pantalla.blit(surf_txt, (16, 12 + i * 22))

    pygame.display.flip()

pygame.quit()
sys.exit()