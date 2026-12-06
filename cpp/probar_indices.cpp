#include <usearch/index_seleccionable.hpp>
#include <exception>
#include <iostream>
#include <vector>

int main() {
    using namespace unum::usearch;

    const std::vector<std::vector<float>> datos = {
        {0, 0}, {1, 0}, {3, 0}, {8, 0}
    };
    const std::vector<float> consulta = {1.1f, 0.0f};

    struct Caso {
        const char* nombre;
        tipo_indice tipo;
        bool adaptativo;
    };

    const Caso casos[] = {
        {"HNSW",              tipo_indice::hnsw,   false},
        {"Vamana", tipo_indice::vamana, true}
    };

    try {
        for (const auto& caso : casos) {
            opciones_indice opciones;
            opciones.tipo = caso.tipo;
            opciones.dimensiones = 2;
            opciones.conectividad = 3;
            opciones.expansion_construccion = 4;
            opciones.expansion_busqueda = 4;
            opciones.alpha_adaptativo = caso.adaptativo;

            indice_seleccionable indice(opciones);
            indice.construir(datos);
            auto vecinos = indice.buscar(consulta, 1);

            if (vecinos.size() != 1 || vecinos[0] != 1) {
                std::cerr << caso.nombre << " fallo. Se esperaba el ID 1\n";
                return 1;
            }

            std::cout << caso.nombre << " -> ID " << vecinos[0] << " OK\n";
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 2;
    }
}