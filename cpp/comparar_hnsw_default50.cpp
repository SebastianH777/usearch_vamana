#include <usearch/index_seleccionable.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace unum::usearch;
using namespace std;
using Reloj = chrono::steady_clock;

constexpr int k = 50;
constexpr int cantidadConsultas = 50;
constexpr unsigned semillaConsultas = 42;

struct Dataset {
    const char* nombre;
    const char* carpeta;
    uint32_t train;
    uint32_t dimension;
    uint32_t test;
    bool vista = false;
};

struct Metodo {
    const char* nombre;
    tipo_indice tipo;
    bool adaptativo;
};

constexpr Dataset datasets[] = {
    {"Fashion-MNIST", "datasets/fashion/converted", 60000, 784, 10000},
    {"SIFT-1M", "datasets/sift/converted", 1000000, 128, 10000},
};

constexpr Dataset adicionales[] = {
    {"MNIST", "datasets/mnist/converted", 60000, 784, 10000},
    {"GIST-1M", "datasets/gist/converted", 1000000, 960, 1000, true},
};

constexpr Metodo metodos[] = {
    {"HNSW", tipo_indice::hnsw, false},
    {"Vamana", tipo_indice::vamana, true},
};

template <typename T>
vector<vector<T>> leerMatriz(const filesystem::path& ruta, uint32_t filas, uint32_t columnas) {
    static_assert(sizeof(T) == 4, "El formato usa elementos de 32 bits");
    ifstream archivo(ruta, ios::binary);
    archivo.exceptions(ios::failbit | ios::badbit);
    array<uint32_t, 2> forma{};
    archivo.read(reinterpret_cast<char*>(forma.data()), sizeof(forma));
    auto bytesFila = static_cast<streamsize>(columnas) * sizeof(T);
    if (forma[0] != filas || forma[1] != columnas ||
        filesystem::file_size(ruta) != sizeof(forma) + static_cast<uintmax_t>(filas) * bytesFila)
        throw runtime_error("Forma o longitud incorrecta en " + ruta.string());

    vector<vector<T>> matriz;
    matriz.reserve(filas);
    for (uint32_t i = 0; i < filas; ++i) {
        matriz.emplace_back(columnas);
        archivo.read(reinterpret_cast<char*>(matriz.back().data()), bytesFila);
    }
    return matriz;
}

shared_ptr<const float> leerVista(const filesystem::path& ruta, uint32_t filas, uint32_t columnas) {
    struct ArchivoMapeado {
        string nombre;
        memory_mapped_file_t mapa;

        explicit ArchivoMapeado(const filesystem::path& ruta) : nombre(ruta.string()), mapa(nombre.c_str()) {}
    };
    auto archivoMapeado = make_shared<ArchivoMapeado>(ruta);
    auto& mapa = archivoMapeado->mapa;
    auto abierto = mapa.open_if_not();
    if (!abierto) throw runtime_error(abierto.error.what());
    array<uint32_t, 2> forma{};
    const auto bytes = sizeof(forma) + uint64_t(filas) * columnas * sizeof(float);
    if (mapa.size() != bytes)
        throw runtime_error("Longitud incorrecta en " + archivoMapeado->nombre);
    memcpy(forma.data(), mapa.data(), sizeof(forma));
    if (forma[0] != filas || forma[1] != columnas)
        throw runtime_error("Forma incorrecta en " + archivoMapeado->nombre);

    // Leer el archivo antes de medir. El mapa permite al SO reciclar pÃ¡ginas
    // sin comprometer una segunda copia privada de los vectores.
    ifstream archivo(ruta, ios::binary);
    archivo.exceptions(ios::failbit | ios::badbit);
    vector<char> bloque(4 * 1024 * 1024);
    for (uint64_t leidos = 0; leidos < bytes;) {
        auto cantidad = min<uint64_t>(bloque.size(), bytes - leidos);
        archivo.read(bloque.data(), static_cast<streamsize>(cantidad));
        leidos += cantidad;
    }
    auto* valores = reinterpret_cast<const float*>(mapa.data() + sizeof(forma));
    return shared_ptr<const float>(archivoMapeado, valores);
}

vector<int> seleccionarConsultas(int cantidad) {
    vector<int> ids(cantidad);
    iota(ids.begin(), ids.end(), 0);
    mt19937 generador(semillaConsultas);
    // Primeros 50 pasos de Fisher-Yates. Rechazar el sobrante evita sesgo
    // y produce los mismos IDs con cualquier biblioteca estÃ¡ndar.
    constexpr uint64_t rango = uint64_t{mt19937::max()} + 1;
    for (int i = 0; i < cantidadConsultas; ++i) {
        const auto restantes = static_cast<uint32_t>(cantidad - i);
        uint32_t valor;
        do {
            valor = generador();
        } while (valor >= rango - rango % restantes);
        swap(ids[i], ids[i + valor % restantes]);
    }
    ids.resize(cantidadConsultas);
    return ids;
}

int contarAciertosRecall50(const vector<uint32_t>& esperados, const vector<int>& devueltos) {
    const auto fin = esperados.begin() + k;
    int aciertos = 0;
    for (auto id = devueltos.begin(); id != devueltos.end(); ++id)
        if (*id >= 0 && find(devueltos.begin(), id, *id) == id &&
            find(esperados.begin(), fin, static_cast<uint32_t>(*id)) != fin)
            ++aciertos;
    return aciertos;
}

template <typename Iterator>
void escribirIds(ostream& csv, Iterator inicio, Iterator fin) {
    for (auto it = inicio; it != fin; ++it) {
        if (it != inicio) csv << ' ';
        csv << *it;
    }
}

void ejecutarDataset(const Dataset& dataset, ostream& resumen, ostream& detalle) {
    const filesystem::path carpeta(dataset.carpeta);
    cerr << dataset.nombre << " | Leyendo " << dataset.train << " vectores" << endl;
    vector<vector<float>> train;
    shared_ptr<const float> vista;
    if (dataset.vista)
        vista = leerVista(carpeta / "base.fbin", dataset.train, dataset.dimension);
    else
        train = leerMatriz<float>(carpeta / "base.fbin", dataset.train, dataset.dimension);
    const auto test = leerMatriz<float>(carpeta / "queries.fbin", dataset.test, dataset.dimension);
    const auto vecinos = leerMatriz<uint32_t>(carpeta / "groundtruth.ibin", dataset.test, 100);
    for (const auto& fila : vecinos)
        if (any_of(fila.begin(), fila.end(), [&](uint32_t id) { return id >= dataset.train; }))
            throw runtime_error("ID de ground truth fuera del train");
    const auto consultas = seleccionarConsultas(static_cast<int>(test.size()));

    for (const auto& metodo : metodos) {
        if (metodo.tipo != tipo_indice::hnsw) continue;
        opciones_indice opciones;
        opciones.tipo = metodo.tipo;
        opciones.dimensiones = dataset.dimension;
        opciones.conectividad = unum::usearch::default_connectivity();
        opciones.expansion_construccion = unum::usearch::default_expansion_add();
        opciones.expansion_busqueda = unum::usearch::default_expansion_search();
        opciones.alpha = 1.2f;
        opciones.alpha_adaptativo = metodo.adaptativo;
        opciones.semilla = 42;
        opciones.reparar_conectividad = false;

        cerr << dataset.nombre << " | " << metodo.nombre << " | Construyendo" << endl;
        const auto inicioIndice = Reloj::now();
        const indice_seleccionable indice = [&] {
            indice_seleccionable nuevo(opciones);
            if (vista)
                nuevo.construir_vista(vista, dataset.train, [](int n) {
                    cerr << "HNSW | Vectores insertados: " << n << endl;
                });
            else
                nuevo.construir(train);
            return nuevo;
        }();
        const double indexado = chrono::duration<double>(Reloj::now() - inicioIndice).count();
        if (indice.cantidad() != static_cast<int>(dataset.train))
            throw logic_error("Cantidad indexada incorrecta");

        struct Medicion {
            vector<int> ids;
            double us = 0;
        };
        array<Medicion, cantidadConsultas> mediciones;
        for (size_t i = 0; i < consultas.size(); ++i) {
            const auto& consulta = test[consultas[i]];
            const auto inicioQuery = Reloj::now();
            auto ids = indice.buscar(consulta, k);
            const double us = chrono::duration<double, micro>(Reloj::now() - inicioQuery).count();
            mediciones[i] = {move(ids), us};
        }

        int aciertosTotales = 0;
        double recallSuma = 0;
        double totalUs = 0;
        for (size_t i = 0; i < consultas.size(); ++i) {
            int id = consultas[i];
            const auto& esperados = vecinos[id];
            const auto& medido = mediciones[i];
            const int aciertos = contarAciertosRecall50(esperados, medido.ids);
            const double recall = 100.0 * aciertos / k;
            aciertosTotales += aciertos;
            recallSuma += recall;
            totalUs += medido.us;
            detalle << dataset.nombre << ',' << metodo.nombre << ',' << id << ',';
            escribirIds(detalle, esperados.begin(), esperados.begin() + k);
            detalle << ',';
            escribirIds(detalle, medido.ids.begin(), medido.ids.end());
            detalle << ',' << aciertos << ',' << recall << ',' << medido.us << '\n';
        }
        const double recallMedio = recallSuma / cantidadConsultas;
        const int posibles = cantidadConsultas * k;
        if (abs(recallMedio - 100.0 * aciertosTotales / posibles) > 1e-9)
            throw logic_error("El recall medio y el acumulado difieren");

        resumen << dataset.nombre << ',' << metodo.nombre << ',' << indice.cantidad() << ','
                << dataset.dimension << ',' << cantidadConsultas << ',' << k << ",l2sq,f32,"
                << opciones.conectividad << ',' << indice.conectividad_base() << ','
                << opciones.expansion_construccion << ',' << opciones.expansion_busqueda << ',';
        if (metodo.tipo == tipo_indice::vamana)
            resumen << "1.2," << opciones.alpha_adaptativo << ',' << opciones.semilla << ",0";
        else
            resumen << ",,,";
        resumen << ',' << semillaConsultas << ",1,1," << aciertosTotales << ',' << posibles << ','
                << recallMedio << ',' << indexado << ',' << totalUs / 1000 << ','
                << totalUs / cantidadConsultas << '\n';
        detalle.flush();
        resumen.flush();
        cerr << dataset.nombre << " | " << metodo.nombre << " | N=" << indice.cantidad()
             << " | " << indexado << " s | Recall@50=" << recallMedio << '%' << endl;
    }
}

bool tieneFilasMNIST(const char* ruta, size_t filas) {
    ifstream csv(ruta);
    string linea;
    if (!getline(csv, linea)) return false;
    size_t cantidad = 0;
    while (getline(csv, linea)) {
        if (linea.compare(0, 6, "MNIST,") != 0) return false;
        ++cantidad;
    }
    return cantidad == filas;
}

int main(int argc, char** argv) {
    const string modo = argc == 2 ? argv[1] : "";
    if (argc > 2 || (argc == 2 && modo != "adicionales" && modo != "continuar-gist")) {
        cerr << "Uso: comparar_datasets_reales [adicionales|continuar-gist]\n";
        return 2;
    }
    try {
        bool extra = !modo.empty();
        bool continuar = modo == "continuar-gist";
        const char* resumenRuta = extra ? "resultados_datasets_adicionales.csv" : "resumen_hnsw_default50.csv";
        const char* detalleRuta = extra ? "detalle_consultas_adicionales.csv" : "detalle_hnsw_default50.csv";
        if (continuar && (!tieneFilasMNIST(resumenRuta, 3) || !tieneFilasMNIST(detalleRuta, 150)))
            throw runtime_error("Para continuar se requieren solo las 3 combinaciones completas de MNIST");
        auto escritura = continuar ? ios::app : ios::trunc;
        ofstream resumen(resumenRuta, escritura);
        ofstream detalle(detalleRuta, escritura);
        for (auto* csv : {&resumen, &detalle}) {
            csv->exceptions(ios::failbit | ios::badbit);
            csv->imbue(locale::classic());
            *csv << fixed << setprecision(9);
        }
        if (continuar) {
            ejecutarDataset(adicionales[1], resumen, detalle);
        } else {
            resumen << "dataset,indice,n_indexado,dimension,consultas,k,metrica,escalar,"
                   "conectividad,conectividad_base,expansion_construccion,expansion_busqueda,"
                   "alpha_base,alpha_adaptativo,semilla_construccion_vamana,reparar_vamana,"
                   "semilla_consultas,hilos_indexado,hilos_busqueda,aciertos,aciertos_posibles,"
                   "recall50_pct,indexado_s,consultas_total_ms,consulta_media_us\n";
            detalle << "dataset,indice,id_consulta,ids_esperados,ids_devueltos,aciertos,recall50_pct,consulta_us\n";
            for (const auto& dataset : extra ? adicionales : datasets)
                ejecutarDataset(dataset, resumen, detalle);
        }
        resumen.close();
        detalle.close();
    } catch (const exception& error) {
        cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
