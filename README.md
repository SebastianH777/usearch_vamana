# Integración de Vamana como alternativa a HNSW en USearch

Proyecto en C++ basado en USearch 2.26.3. El selector permite construir un índice
HNSW o Vamana y consultar ambos mediante la misma interfaz. La implementación
de Vamana ajusta el alfa de poda por nodo en la segunda pasada.

## Archivos principales

- include/usearch/index_vamana.hpp: construcción, búsqueda y poda del grafo.
- include/usearch/index_seleccionable.hpp: selección entre HNSW y Vamana.
- cpp/probar_indices.cpp: prueba pequeña con un vecino conocido.
- cpp/comparar_recall50.cpp: comparación con configuración común 40/40/80.
- cpp/comparar_hnsw_default50.cpp: referencia HNSW con parámetros predeterminados.
- resultados/recall50.csv: mediciones del informe, con tiempos y parámetros.
- README-USearch.md: documentación original de USearch.

## Compilación y prueba rápida en Windows

Desde la raíz del repositorio, con CMake y Visual Studio 2022 con C++ x64:

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DUSEARCH_BUILD_TEST_CPP=ON -DUSEARCH_BUILD_BENCH_CPP=OFF
cmake --build build --config Release --target probar_indices comparar_recall50 comparar_hnsw_default50
& (Get-ChildItem build -Recurse -Filter probar_indices.exe -File | Select-Object -First 1).FullName



```

## Repetir el experimento

Desde la raiz del proyecto, colocar base.fbin, queries.fbin y groundtruth.ibin
en datasets/fashion/converted/ y datasets/sift/converted/.

Ejecutar comparar_recall50.exe y comparar_hnsw_default50.exe desde la raiz.
Cada indice recibe las mismas 50 consultas y busca 50 vecinos por consulta.
Las mediciones del informe estan en resultados/recall50.csv.