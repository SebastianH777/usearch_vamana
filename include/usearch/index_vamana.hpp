#pragma once

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace unum {
namespace usearch {
namespace vamana {

using namespace std;

struct Nodo {
    vector<float> datos;
    vector<int> vecinos;
    const float* vista = nullptr;

    const float* valores() const noexcept { return vista ? vista : datos.data(); }
};

struct ResultadoBusqueda {
    vector<int> mejores;
    vector<int> visitados;
    int calculosDistancia = 0;
};

struct DiagnosticoConstruccion {
    vector<float> alfasSegundaPasada;
    vector<bool> vecinosCambiaron;
    int alcanzablesPrimeraPasada = 0;
};

class GrafoVamana {
    struct Candidato {
        double distancia;
        int id;
        bool visitado = false;

        bool operator<(const Candidato& otro) const {
            return distancia == otro.distancia ? id < otro.id : distancia < otro.distancia;
        }
    };

    struct EspacioBusqueda {
        vector<unsigned> marcas;
        vector<Candidato> candidatos;
        unsigned generacion = 0;

        explicit EspacioBusqueda(size_t n) : marcas(n) {}
    };

    vector<Nodo> nodos;
    int dimensiones;
    int R;
    int entrada = -1;
    vector<size_t> offsetsInversos;
    vector<int> aristasInversas;

    void invalidarInversas() {
        offsetsInversos.clear();
        aristasInversas.clear();
    }

    // El nodo mas cercano al centroide minimiza la suma de distancias al cuadrado.
    int representanteCentroide() const {
        vector<double> centro(dimensiones);
        for (const auto& nodo : nodos)
            for (int i = 0; i < dimensiones; ++i)
                centro[i] += nodo.valores()[i];
        for (auto& x : centro)
            x /= nodos.size();

        int mejor = 0;
        double minimo = numeric_limits<double>::infinity();
        for (int p = 0; p < cantidadNodos(); ++p) {
            double suma = 0;
            for (int i = 0; i < dimensiones; ++i) {
                double delta = nodos[p].valores()[i] - centro[i];
                suma += delta * delta;
            }
            if (suma < minimo) {
                minimo = suma;
                mejor = p;
            }
        }
        return mejor;
    }

    // Si la lista salió de una poda con el mismo alfa, sus pares ya cumplen
    // el criterio. Solo el candidato nuevo puede modificar esa propiedad.
    void podarReciproco(int origen, int nuevo, float alpha) {
        auto& lista = nodos[origen].vecinos;
        double distanciaNueva = distanciaNodos(origen, nuevo);
        double alpha2 = static_cast<double>(alpha) * alpha;
        auto posicion = lista.begin();
        for (; posicion != lista.end(); ++posicion) {
            // La poda completa agrega primero el candidato nuevo y desempata
            // de forma estable; el nuevo precede a vecinos a igual distancia.
            if (distanciaNodos(origen, *posicion) >= distanciaNueva)
                break;
            if (alpha2 * distanciaNodos(*posicion, nuevo) <= distanciaNueva)
                return;
        }
        if (posicion == lista.end())
            return; // La lista ya tiene R candidatos anteriores.
        auto fin = remove_if(posicion, lista.end(), [&](int vecino) {
            return alpha2 * distanciaNodos(nuevo, vecino) <= distanciaNodos(origen, vecino);
        });
        auto indice = posicion - lista.begin();
        lista.erase(fin, lista.end());
        lista.insert(lista.begin() + indice, nuevo);
        if (static_cast<int>(lista.size()) > R)
            lista.pop_back();
    }

    bool vectorValido(const vector<float>& datos) const {
        return (int)datos.size() == dimensiones &&
            all_of(datos.begin(), datos.end(), [](float x) { return isfinite(x); });
    }

    // Estima la densidad usando el radio hasta el octavo vecino aproximado.
    // Se calcula una vez, con el grafo que deja la primera pasada.
    vector<float> calcularAlfasLocales(float alpha, int L, EspacioBusqueda& espacio) const {
        int n = cantidadNodos();
        vector<float> alfas(n, alpha);
        int kLocal = min(8, min(n - 1, L - 1));
        if (kLocal <= 0 || alpha == 1.0f) return alfas;

        vector<double> radios(n, -1);
        vector<double> muestra;
        for (int p = 0; p < n; p++) {
            auto ids = recorrer(nodos[p].valores(), entrada, kLocal + 1, L, espacio, false).mejores;
            ids.erase(remove(ids.begin(), ids.end(), p), ids.end());
            if ((int)ids.size() >= kLocal) {
                radios[p] = sqrt(distanciaNodos(p, ids[kLocal - 1]));
                muestra.push_back(radios[p]);
            }
        }
        if (muestra.empty()) return alfas;
        sort(muestra.begin(), muestra.end());
        double mediana = (muestra[(muestra.size() - 1) / 2] + muestra[muestra.size() / 2]) / 2;
        for (int p = 0; p < n; p++) {
            if (radios[p] < 0 || radios[p] + mediana == 0) continue;
            // Zona dispersa: alpha mayor, se podan menos candidatos.
            double factor = 2 * radios[p] / (radios[p] + mediana);
            alfas[p] = static_cast<float>(1 + (alpha - 1.0) * factor);
        }
        return alfas;
    }
public:
    GrafoVamana(int d, int r) : dimensiones(d), R(r) {
        if (d <= 0 || r <= 0) throw invalid_argument("d y R deben ser positivos");
    }

    int insertar(vector<float> datos) {
        if (!vectorValido(datos))
            return -1;

        invalidarInversas();
        nodos.push_back({ move(datos),{} });
        return (int)nodos.size() - 1;
    }

    // El llamador conserva la fila validada mientras exista el grafo.
    void insertarVista(const float* datos) {
        invalidarInversas();
        nodos.push_back({{}, {}, datos});
    }

    bool conectar(int origen, int destino) {
        int n = (int)nodos.size();

        if (origen < 0 || destino < 0 ||
            origen >= n || destino >= n ||
            origen == destino)
            return false;

        vector<int>& lista = nodos[origen].vecinos;

        if ((int)lista.size() >= R)
            return false;

        for (int v : lista)
            if (v == destino) return false;

        invalidarInversas();
        lista.push_back(destino);
        return true;
    }

    void mostrar() const {
        for (int i = 0; i < (int)nodos.size(); i++) {
            cout << "Nodo " << i << " -> ";

            for (int v : nodos[i].vecinos)
                cout << v << " ";

            cout << '\n';
        }
    }

    double distancia(const vector<float>& a, const vector<float>& b) const {
        if ((int)a.size() != dimensiones || (int)b.size() != dimensiones)
            throw invalid_argument("Dimension incorrecta");
        return distanciaFilas(a.data(), b.data());
    }

private:
    double distanciaFilas(const float* a, const float* b) const {
        double suma = 0;
        int i = 0;
#if defined(__AVX2__)
        __m256d acumulado = _mm256_setzero_pd();
        for (; i <= dimensiones - 4; i += 4) {
            auto x = _mm256_cvtps_pd(_mm_loadu_ps(a + i));
            auto y = _mm256_cvtps_pd(_mm_loadu_ps(b + i));
            auto delta = _mm256_sub_pd(x, y);
            acumulado = _mm256_add_pd(acumulado, _mm256_mul_pd(delta, delta));
        }
        double parciales[4];
        _mm256_storeu_pd(parciales, acumulado);
        suma = (parciales[0] + parciales[1]) + (parciales[2] + parciales[3]);
#endif
        for (; i < dimensiones; i++) {
            double diferencia = static_cast<double>(a[i]) - b[i];
            suma += diferencia * diferencia;
        }

        return suma;
    }

public:
    double distanciaNodos(int a, int b) const {
        int n = (int)nodos.size();

        if (a < 0 || b < 0 || a >= n || b >= n)
            return -1;

        return distanciaFilas(nodos[a].valores(), nodos[b].valores());
    }

    int medoid() const {
        if (nodos.empty()) return -1;

        int mejorNodo = 0;
        double mejorSuma = -1;

        for (int i = 0; i < (int)nodos.size(); i++) {
            double suma = 0;

            for (int j = 0; j < (int)nodos.size(); j++) {
                suma += sqrt(distanciaNodos(i, j));
            }

            if (mejorSuma < 0 || suma < mejorSuma) {
                mejorSuma = suma;
                mejorNodo = i;
            }
        }

        return mejorNodo;
    }

    void robustPrune(int origen, vector<int> candidatos, float alpha, bool porOcupacion = false) {
        int n = (int)nodos.size();

        if (origen < 0 || origen >= n || !isfinite(alpha) || alpha < 1.0f || R <= 0)
            return;

        invalidarInversas();
        for (int v : nodos[origen].vecinos)
            candidatos.push_back(v);

        vector<pair<double, int>> disponibles;
        disponibles.reserve(candidatos.size());
        for (int v : candidatos) {
            if (v >= 0 && v < n && v != origen &&
                none_of(disponibles.begin(), disponibles.end(), [v](const auto& par) { return par.second == v; })) {
                disponibles.emplace_back(distanciaNodos(origen, v), v);
            }
        }
        stable_sort(disponibles.begin(), disponibles.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });

        auto& vecinos = nodos[origen].vecinos;
        auto podar = [&](vector<pair<double, int>>& lista, float alfa) {
            vecinos.clear();
            double alpha2 = static_cast<double>(alfa) * alfa;
            while (!lista.empty() && (int)vecinos.size() < R) {
                int elegido = lista.front().second;
                vecinos.push_back(elegido);
                lista.erase(remove_if(lista.begin(), lista.end(),
                    [&](const auto& candidato) {
                        return candidato.second == elegido ||
                            alpha2 * distanciaNodos(elegido, candidato.second) <= candidato.first;
                    }), lista.end());
            }
        };
        if (porOcupacion && alpha > 1.0f && disponibles.size() >= static_cast<size_t>(R)) {
            auto ensayo = disponibles;
            podar(ensayo, 1.0f + 0.25f * (alpha - 1.0f));
            if (vecinos.size() >= static_cast<size_t>(R - R / 5)) return;
        }
        podar(disponibles, alpha);
    }

private:
    ResultadoBusqueda recorrer(const float* consulta, int inicio, int k, int L,
                                 EspacioBusqueda& espacio, bool registrarVisitados, bool refinar = false) const {
        ResultadoBusqueda resultado;
        if (++espacio.generacion == 0) {
            fill(espacio.marcas.begin(), espacio.marcas.end(), 0);
            ++espacio.generacion;
        }
        auto& candidatos = espacio.candidatos;
        candidatos.clear();
        candidatos.reserve(static_cast<size_t>(L) + 1);
        candidatos.push_back({distanciaFilas(nodos[inicio].valores(), consulta), inicio, false});
        espacio.marcas[inicio] = espacio.generacion;
        resultado.calculosDistancia = 1;
        while (true) {
            auto siguiente = find_if(candidatos.begin(), candidatos.end(),
                [](const Candidato& candidato) { return !candidato.visitado; });
            if (siguiente == candidatos.end()) break;
            int actual = siguiente->id;
            siguiente->visitado = true;
            if (registrarVisitados)
                resultado.visitados.push_back(actual);

            for (int vecino : nodos[actual].vecinos) {
                if (espacio.marcas[vecino] == espacio.generacion) continue;
                espacio.marcas[vecino] = espacio.generacion;
                Candidato candidato{distanciaFilas(nodos[vecino].valores(), consulta), vecino, false};
                resultado.calculosDistancia++;
                if (static_cast<int>(candidatos.size()) == L && !(candidato < candidatos.back()))
                    continue;
                candidatos.insert(lower_bound(candidatos.begin(), candidatos.end(), candidato), candidato);
                if (static_cast<int>(candidatos.size()) > L)
                    candidatos.pop_back();
            }
        }
        int cantidad = min(k, static_cast<int>(candidatos.size()));
        if (refinar && cantidad) {
            // Conservar los finalistas originales aunque entren mejores candidatos.
            vector<int> finalistas;
            finalistas.reserve(cantidad);
            for (int i = 0; i < cantidad; ++i) finalistas.push_back(candidatos[i].id);
            candidatos.resize(cantidad);
            for (int v : finalistas) {
                for (size_t j = offsetsInversos[v]; j < offsetsInversos[v + 1]; ++j) {
                    int id = aristasInversas[j];
                    if (espacio.marcas[id] == espacio.generacion) continue;
                    espacio.marcas[id] = espacio.generacion;
                    Candidato c{distanciaFilas(nodos[id].valores(), consulta), id, false};
                    ++resultado.calculosDistancia;
                    if (static_cast<int>(candidatos.size()) == k && !(c < candidatos.back())) continue;
                    candidatos.insert(lower_bound(candidatos.begin(), candidatos.end(), c), c);
                    if (static_cast<int>(candidatos.size()) > k) candidatos.pop_back();
                }
            }
            cantidad = static_cast<int>(candidatos.size());
        }
        resultado.mejores.reserve(cantidad);
        for (int i = 0; i < cantidad; ++i)
            resultado.mejores.push_back(candidatos[i].id);
        return resultado;
    }

public:
    ResultadoBusqueda greedySearch(const vector<float>& consulta, int inicio, int k, int L) const {
        if (!vectorValido(consulta) || inicio < 0 || inicio >= cantidadNodos() || k <= 0 || L < k)
            return {};
        thread_local EspacioBusqueda espacio(0);
        if (espacio.marcas.size() < nodos.size())
            espacio.marcas.resize(nodos.size());
        return recorrer(consulta.data(), inicio, k, min(L, cantidadNodos()), espacio, true);
    }

    void construir(int L, float alpha, unsigned semilla = 42, bool adaptativo = false,
                   DiagnosticoConstruccion* diagnostico = nullptr, bool porOcupacion = false) {
        int n = (int)nodos.size();

        if (n == 0 || R <= 0 || L < 1 || !isfinite(alpha) || alpha < 1.0f)
            return;

        invalidarInversas();
        mt19937 generador(semilla);
        int limite = min(R, n - 1);

        if (n <= 4096) {
            for (int i = 0; i < n; ++i) {
                vector<int> opciones;
                for (int j = 0; j < n; ++j)
                    if (i != j) opciones.push_back(j);
                shuffle(opciones.begin(), opciones.end(), generador);
                nodos[i].vecinos.assign(opciones.begin(), opciones.begin() + limite);
            }
            entrada = medoid();
        } else {
            vector<int> marcas(n - 1, -1);
            for (int i = 0; i < n; ++i) {
                auto& vecinos = nodos[i].vecinos;
                vecinos.clear();
                vecinos.reserve(limite);
                // Muestreo uniforme sin reemplazo de Floyd; omite el propio ID.
                for (int j = n - 1 - limite; j < n - 1; ++j) {
                    int id = uniform_int_distribution<int>(0, j)(generador);
                    if (marcas[id] == i) id = j;
                    marcas[id] = i;
                    vecinos.push_back(id + (id >= i));
                }
            }
            entrada = representanteCentroide();
        }

        vector<int> orden(n);
        iota(orden.begin(), orden.end(), 0);

        vector<float> alfas(n, 1.0f);
        vector<float> alfaUltimaPoda(n, 0.0f);
        EspacioBusqueda espacio(nodos.size());
        vector<vector<int>> vecinosPrimeraPasada;
        for (int pasada = 0; pasada < 2; pasada++) {
            if (pasada == 1) {
                if (adaptativo) alfas = calcularAlfasLocales(alpha, L, espacio);
                else fill(alfas.begin(), alfas.end(), alpha);
                if (diagnostico) {
                    diagnostico->alfasSegundaPasada = alfas;
                    diagnostico->alcanzablesPrimeraPasada = alcanzables();
                    vecinosPrimeraPasada.reserve(n);
                    for (const auto& nodo : nodos)
                        vecinosPrimeraPasada.push_back(nodo.vecinos);
                }
            }
            const bool ajustar = porOcupacion && pasada == 1;
            shuffle(orden.begin(), orden.end(), generador);

            for (int p : orden) {
                ResultadoBusqueda busqueda =
                    recorrer(nodos[p].valores(), entrada, 1, min(L, n), espacio, true);

                robustPrune(p, move(busqueda.visitados), alfas[p], ajustar);
                alfaUltimaPoda[p] = alfas[p];

                vector<int> vecinosP = nodos[p].vecinos;

                for (int v : vecinosP) {
                    bool existe = false;

                    for (int anterior : nodos[v].vecinos)
                        if (anterior == p) existe = true;

                    if (existe) continue;

                    if ((int)nodos[v].vecinos.size() < R) {
                        nodos[v].vecinos.push_back(p);
                        alfaUltimaPoda[v] = 0.0f;
                    }
                    else if (!ajustar && alfaUltimaPoda[v] == alfas[v]) {
                        podarReciproco(v, p, alfas[v]);
                    }
                    else {
                        robustPrune(v, { p }, alfas[v], ajustar);
                        alfaUltimaPoda[v] = alfas[v];
                    }
                }
            }
        }
        if (diagnostico) {
            diagnostico->vecinosCambiaron.resize(n);
            for (int p = 0; p < n; ++p)
                diagnostico->vecinosCambiaron[p] =
                    !is_permutation(vecinosPrimeraPasada[p].begin(), vecinosPrimeraPasada[p].end(),
                                    nodos[p].vecinos.begin(), nodos[p].vecinos.end());
        }
    }

    void prepararInversas() {
        if (offsetsInversos.size() == nodos.size() + 1) return;
        vector<size_t> offsets(nodos.size() + 1, 0);
        for (const auto& nodo : nodos)
            for (int v : nodo.vecinos) ++offsets[static_cast<size_t>(v) + 1];
        partial_sum(offsets.begin(), offsets.end(), offsets.begin());
        vector<int> aristas(offsets.back());
        auto cursor = offsets;
        for (int p = 0; p < cantidadNodos(); ++p)
            for (int v : nodos[p].vecinos) aristas[cursor[v]++] = p;
        aristasInversas.swap(aristas);
        offsetsInversos.swap(offsets);
    }

    vector<int> buscar(const vector<float>& consulta, int k, int L, bool refinar = false) const {
        if (!vectorValido(consulta) || entrada < 0 || k <= 0 || k > L) return {};
        if (refinar && offsetsInversos.size() != nodos.size() + 1)
            throw logic_error("Primero llama a prepararInversas()");
        thread_local EspacioBusqueda espacio(0);
        if (espacio.marcas.size() < nodos.size()) espacio.marcas.resize(nodos.size());
        return recorrer(consulta.data(), entrada, k, min(L, cantidadNodos()), espacio, false, refinar).mejores;
    }

    ResultadoBusqueda buscarDetalle(
        const vector<float>& consulta, int k, int L) const {

        return greedySearch(consulta, entrada, k, L);
    }

    vector<int> buscarExacto(const vector<float>& consulta, int k) const {
        if (!vectorValido(consulta) || k <= 0)
            return {};

        vector<pair<double, int>> orden;
        for (int i = 0; i < cantidadNodos(); i++)
            orden.emplace_back(distanciaFilas(nodos[i].valores(), consulta.data()), i);
        int limite = min(k, cantidadNodos());
        partial_sort(orden.begin(), orden.begin() + limite, orden.end());
        vector<int> ids;
        for (int i = 0; i < limite; i++) ids.push_back(orden[i].second);
        return ids;
    }

    bool revisarGrafo() const {
        int n = (int)nodos.size();

        for (int i = 0; i < n; i++) {
            if ((int)nodos[i].vecinos.size() > R)
                return false;

            vector<bool> visto(n, false);

            for (int v : nodos[i].vecinos) {
                if (v < 0 || v >= n || v == i)
                    return false;

                if (visto[v])
                    return false;

                visto[v] = true;
            }
        }

        return true;
    }

    int alcanzables() const {
        int n = (int)nodos.size();

        if (entrada < 0 || entrada >= n)
            return 0;

        vector<bool> visto(n, false);
        vector<int> cola;

        cola.push_back(entrada);
        visto[entrada] = true;

        int pos = 0;

        while (pos < (int)cola.size()) {
            int actual = cola[pos];
            pos++;

            for (int v : nodos[actual].vecinos) {
                if (v < 0 || v >= n)
                    continue;

                if (!visto[v]) {
                    visto[v] = true;
                    cola.push_back(v);
                }
            }
        }

        return (int)cola.size();
    }

    int repararConectividad() {
        invalidarInversas();
        int n = (int)nodos.size();

        if (entrada < 0 || entrada >= n || R <= 0)
            return 0;

        int cambios = 0;

        while (true) {
            vector<bool> visto(n, false);
            vector<int> padre(n, -1);
            vector<int> cola = { entrada };

            visto[entrada] = true;

            for (int i = 0; i < (int)cola.size(); i++) {
                int u = cola[i];

                for (int v : nodos[u].vecinos) {
                    if (v >= 0 && v < n && !visto[v]) {
                        visto[v] = true;
                        padre[v] = u;
                        cola.push_back(v);
                    }
                }
            }

            if ((int)cola.size() == n)
                break;

            int origen = -1;
            int destino = -1;
            int reemplazar = -1;
            double mejorDistancia = numeric_limits<double>::infinity();

            for (int u : cola) {
                int posicion = -1;

                if ((int)nodos[u].vecinos.size() >= R) {
                    double distanciaMayor = -1;

                    for (int i = 0; i < (int)nodos[u].vecinos.size(); i++) {
                        int v = nodos[u].vecinos[i];

                        if (v < 0 || v >= n || padre[v] == u)
                            continue;

                        double d = distanciaNodos(u, v);

                        if (d > distanciaMayor) {
                            distanciaMayor = d;
                            posicion = i;
                        }
                    }

                    if (posicion == -1)
                        continue;
                }

                for (int v = 0; v < n; v++) {
                    if (visto[v])
                        continue;

                    double d = distanciaNodos(u, v);

                    if (d < mejorDistancia) {
                        mejorDistancia = d;
                        origen = u;
                        destino = v;
                        reemplazar = posicion;
                    }
                }
            }

            if (origen == -1)
                break;

            if ((int)nodos[origen].vecinos.size() < R)
                nodos[origen].vecinos.push_back(destino);
            else
                nodos[origen].vecinos[reemplazar] = destino;

            cambios++;
        }

        return cambios;
    }

    vector<int> noAlcanzables() const {
        int n = (int)nodos.size();

        vector<bool> visto(n, false);
        vector<int> cola;

        if (entrada >= 0 && entrada < n) {
            cola.push_back(entrada);
            visto[entrada] = true;
        }

        int pos = 0;

        while (pos < (int)cola.size()) {
            int actual = cola[pos++];

            for (int v : nodos[actual].vecinos) {
                if (v >= 0 && v < n && !visto[v]) {
                    visto[v] = true;
                    cola.push_back(v);
                }
            }
        }

        vector<int> faltantes;

        for (int i = 0; i < n; i++) {
            if (!visto[i])
                faltantes.push_back(i);
        }

        return faltantes;
    }

    int gradoEntrada(int id) const {
        if (id < 0 || id >= (int)nodos.size())
            return -1;

        int cantidad = 0;

        for (const Nodo& nodo : nodos) {
            for (int v : nodo.vecinos) {
                if (v == id)
                    cantidad++;
            }
        }

        return cantidad;
    }

    int cantidadNodos() const {
        return (int)nodos.size();
    }

};


} // namespace vamana
} // namespace usearch
} // namespace unum

