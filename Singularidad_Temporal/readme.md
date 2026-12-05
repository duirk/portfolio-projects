# Matrix 3D + Entrenamiento Torch MP4 (`resultado.safetensors`)

Aplicación interactiva en **Pygame** y **PyTorch** que combina una escena 3D procedural con deformación relativista/singularidad ("Matrix 3D") y el entrenamiento progresivo de una red neuronal implícita sobre los fotogramas de un vídeo `.mp4`, exportando pesos y secuencias a `resultado.safetensors`[cite: 1].

## Características principales

* **Escena 3D procedural con deformación relativista**
  * Calle generada dinámicamente con edificios, tiendas (vitrinas y toldos), peatones con antorchas y aves en vuelo
  * Deformación espacial, atracción/remolino hacia una singularidad móvil, dilatación temporal y efecto *redshift* / atenuación lumínica
  * Cámara 3D con proyección en perspectiva y control de rotación e inclinación
* **Entrenamiento espacio-temporal con PyTorch**
  * Modelo `RedVideoMatrix` (MLP con `SiLU` y `Sigmoid`) que mapea `(x, y, t_norm)` a color RGB en `[0, 1]`
  * Lee los fotogramas del `.mp4` mediante OpenCV, los redimensiona a `64x48` y entrena durante `12` épocas con `Adam` (`lr=2e-3`) y `MSELoss`
  * El ritmo de pasos por *tick* se escala con la velocidad de flujo de la escena (`vel_flujo`) y la dilatación temporal
* **Exportación a SafeTensors**
  * Al completar el entrenamiento, guarda en `resultado.safetensors`:
    * Pesos del modelo (`model.*`)
    * Secuencia reconstruida (`mp4_entrenado`, forma `[N, 3, 48, 64]`)
    * Secuencia original redimensionada (`mp4_original`, forma `[N, 3, 48, 64]`)[cite: 1]

## Requisitos

* Python 3.9+
* `pygame`
* `numpy`
* `torch`
* `safetensors`
* `opencv-python` (`cv2`, necesario para cargar archivos `.mp4`)
* `tk` / `tkinter` (opcional, para el diálogo gráfico de selección de archivo)[cite: 1]

Instalación de dependencias básicas:

```bash
pip install pygame numpy torch safetensors opencv-python
```[cite: 1]

## Uso

Ejecuta el script:

```bash
python 44.py
```

1. Haz clic en el botón **CARGAR MP4** en la esquina superior derecha para seleccionar un vídeo `.mp4`.
2. Observa en el HUD el progreso de épocas, pérdida (`Loss`) y estado del entrenamiento.
3. Al finalizar las épocas configuradas, se generará automáticamente `resultado.safetensors` en el directorio de trabajo[cite: 1].

## Controles

| Tecla / Acción | Función |
| :--- | :--- |
| **Clic en `CARGAR MP4`** | Abre el selector de archivo `.mp4` |
| **`Flecha Izquierda` / `Derecha`** | Disminuye / aumenta la velocidad de flujo (`vel_flujo`) |
| **`Flecha Arriba` / `Abajo`** | Ajusta el cabeceo (`pitch`) de la cámara |
| **`Q` / `E`** | Rota la cámara a izquierda / derecha (`yaw`) |
| **`W` / `S`** | Aumenta / disminuye el radio/intensidad `Rs` de la singularidad |
| **`D` / `A`** | Aumenta / disminuye la velocidad relativista `v/c` |
| **`R`** | Restablece cámara y parámetros iniciales |[cite: 1]

## Notas y limitaciones

* El entrenamiento se ejecuta en el hilo principal dentro del bucle de Pygame (`DISPOSITIVO` usa `cuda` si está disponible, o `cpu` en caso contrario).
* Los fotogramas se procesan a resolución `64x48` para mantener el entrenamiento ágil en tiempo real[cite: 1].
