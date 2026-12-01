# Función para el tamaño de muestra
import numpy as np

def tamano_muestra_proporcion (n0, zeta):
    n = np.ceil((n0*(zeta**2)*0.5*0.5)/((0.05**2)*(n0-1)+(zeta**2)*0.5*0.5))
    return n