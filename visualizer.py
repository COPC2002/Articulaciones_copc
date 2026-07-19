import numpy as np
import matplotlib.pyplot as plt

def visualize_skeleton(skeleton_data):
    # FunciÃ³n simplificada para visualizar articulaciones
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    joints = skeleton_data['joints'] # (Frames, 25, 3)
    
    # Dibujar primer frame como ejemplo
    frame = joints[0]
    ax.scatter(frame[:,0], frame[:,1], frame[:,2])
    plt.show()

print("Este es un script base para procesar archivos .skeleton")
print("Coloca tus archivos .skeleton en la carpeta /data")
