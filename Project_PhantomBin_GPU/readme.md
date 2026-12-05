# Pipeline de Vídeo con Cristal Espectral y Píxeles Fantasma (CUDA / CuPy)

Un pipeline de procesamiento de vídeo acelerado por GPU en tiempo real desarrollado con Python, CuPy, OpenCV y kernels CUDA personalizados. Combina persistencia temporal multicapa, refracción en múltiples planos de cristal, reflejos sutiles en movimiento y una silueta arquitectónica procedural a resolución 1080p.

## Características

* **Persistencia Fantasma Multicapa (`all_pixels_ghost_pipeline_kernel`)**: Rastrea el decaimiento de intensidad de los píxeles y la activación estocástica a través de 20 planos temporales, reforzado mediante la inyección dinámica de píxeles fantasma adicionales (`inject_extra_ghost_pixels_gpu`).

* **Refracción de Cristal Multiplano**: Simula una capa principal de cristal grueso con reflexión de Fresnel y absorción, junto con 4 planos traseros a distintas profundidades con corrección de color equilibrada entre capas (`glass_color_corr`).

* **Reflejo Sutil en Movimiento**: Aplica una deformación suave de coordenadas radiales y ondulatorias animadas en el tiempo que reacciona a las normales de la superficie sin generar rayas diagonales bruscas.

* **Silueta Arquitectónica Procedural**: Genera un eco espectral de arco y columnata en el horizonte —o acepta una máscara personalizada en escala de grises— refractado a través de los planos traseros de cristal y modulado por el campo fantasma.

* **Reproducción de Audio Sincronizada**: Reproduce la pista de audio del vídeo original en paralelo utilizando `ffplay`.

## Requisitos

* Python 3.10 o superior

* GPU NVIDIA compatible con CUDA

* [CuPy](https://cupy.dev/) (acorde a tu versión de CUDA instalada, por ejemplo `cupy-cuda12x`)

* OpenCV (`opencv-python`)

* NumPy (`numpy`)

* FFmpeg / `ffplay` disponible en el `PATH` del sistema (opcional, para reproducir el audio)

## Instalación

```bash
pip install numpy opencv-python cupy-cuda12x
```

## Uso

1. Modifica `video_path` en el bloque `__main__` de tu script para apuntar a tu archivo `.mp4`.

2. Ejecuta el script:

```bash
python "phantom mp4.py"
```

3. Pulsa la tecla **`q`** en la ventana de visualización para detener la reproducción y salir limpiamente.

## Parámetros Principales

| Parámetro | Valor por defecto | Descripción |
| :--- | :--- | :--- |
| `target_width` / `target_height` | `1920` / `1080` | Resolución de salida del procesamiento. |
| `num_layers` | `20` | Número de capas de persistencia temporal en el campo fantasma. |
| `extra_ghost_pixels` | `5000` | Cantidad de píxeles fantasma estocásticos adicionales inyectados por fotograma. |
| `thick_glass_px` | `54.0` | Desplazamiento de refracción en píxeles para la capa principal de cristal grueso. |
| `multi_glass_strength` | `0.75` | Peso de mezcla para los 4 planos traseros de reflexión de cristal. |
| `glass_color_corr` | `0.75` | Balance de color cálido-neutro aplicado entre las capas de cristal. |
| `weird_reflection_strength` | `0.12` | Intensidad del reflejo ondulatorio sutil en movimiento. |
| `historic_milestone_strength` | `0.85` | Opacidad del eco espectral de la silueta arquitectónica. |
| `milestone_glass_refract` | `0.65` | Nivel de refracción de la silueta a través de los planos traseros de cristal. |
| `milestone_mask_path` | `None` | Ruta opcional a una imagen de máscara en escala de grises para sustituir el arco procedural. |
| `show_hud` | `True` | Activa o desactiva la superposición en pantalla de resolución y FPS. |