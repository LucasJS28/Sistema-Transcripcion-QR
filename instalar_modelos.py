import argostranslate.package

# Actualiza el índice de paquetes
argostranslate.package.update_package_index()

# Obtiene todos los paquetes disponibles
available_packages = argostranslate.package.get_available_packages()

# Filtra el paquete Español → Inglés
es_en_package = next(
    (pkg for pkg in available_packages if pkg.from_code == "es" and pkg.to_code == "en"),
    None
)

if es_en_package:
    # Descarga e instala el paquete
    es_en_package.download()
    es_en_package.install()
    print("Modelo Español → Inglés instalado correctamente.")
else:
    print("No se encontró el paquete Español → Inglés.")
