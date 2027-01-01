UMBRAL_DIFERENCIA = 0.10
UMBRAL_CONFIANZA = 0.5


def limpiar_dientes(detecciones):
    por_numero = {}
    for numero, confianza in detecciones:
        if numero not in por_numero:
            por_numero[numero] = []
        por_numero[numero].append(confianza)

    dientes = []
    for numero in sorted(por_numero, key=int):
        confianzas = sorted(por_numero[numero], reverse=True)
        mejor = confianzas[0]
        revisar = mejor < UMBRAL_CONFIANZA
        if len(confianzas) > 1:
            segunda = confianzas[1]
            if mejor - segunda < UMBRAL_DIFERENCIA:
                revisar = True
        dientes.append({"diente": numero, "confianza": mejor, "revisar": revisar})
    return dientes