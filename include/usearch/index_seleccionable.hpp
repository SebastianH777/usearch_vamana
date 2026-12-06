#pragma once

#include <usearch/index_dense.hpp>
#include <usearch/index_vamana.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace unum {
namespace usearch {

enum class tipo_indice { hnsw, vamana };

struct opciones_indice {
    tipo_indice tipo = tipo_indice::hnsw;
    int dimensiones = 128;
    int conectividad = 20;
    int expansion_construccion = 40;
    int expansion_busqueda = 40;
    float alpha = 1.2f;
    bool alpha_adaptativo = false;
    bool reparar_conectividad = false;
    unsigned semilla = 42;
    bool poda_por_ocupacion = false;
    bool refinar_inversas = false;
};

class indice_seleccionable {
    opciones_indice opciones_;
    std::shared_ptr<const float> datos_vista_;
    std::unique_ptr<index_dense_t> hnsw_;
    std::unique_ptr<vamana::GrafoVamana> vamana_;
    int cantidad_ = 0;

    void validar_vector(const std::vector<float>& v) const {
        if (v.size() != static_cast<std::size_t>(opciones_.dimensiones))
            throw std::invalid_argument("Dimension incorrecta");

        for (float x : v)
            if (!std::isfinite(x))
                throw std::invalid_argument("El vector contiene un valor no finito");
    }

public:
    explicit indice_seleccionable(opciones_indice opciones)
        : opciones_(opciones) {
        if (opciones_.dimensiones < 1 || opciones_.conectividad < 2 ||
            opciones_.expansion_construccion < 1 || opciones_.expansion_busqueda < 1)
            throw std::invalid_argument("Parametros de indice invalidos");

        if (opciones_.tipo == tipo_indice::vamana &&
            (!std::isfinite(opciones_.alpha) || opciones_.alpha < 1.0f))
            throw std::invalid_argument("Vamana requiere alpha >= 1");
    }

    // El ID de cada vector es su posicion en datos.
    void construir(const std::vector<std::vector<float>>& datos) {
        construir(datos, nullptr);
    }

    void construir(const std::vector<std::vector<float>>& datos,
                   vamana::DiagnosticoConstruccion* diagnostico) {
        if (diagnostico && opciones_.tipo != tipo_indice::vamana)
            throw std::invalid_argument("El diagnostico de construccion requiere Vamana");
        if (datos.empty() ||
            datos.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("Cantidad de vectores invalida");

        for (const auto& v : datos) validar_vector(v);

        construir_impl(static_cast<int>(datos.size()), [&](int i) { return datos[i].data(); },
                       {}, diagnostico);
    }

    // `datos` mantiene vivas las filas contiguas e inmutables del indice.
    void construir_vista(std::shared_ptr<const float> datos, std::size_t cantidad,
                          void (*progreso)(int) = nullptr) {
        if (!datos || !cantidad ||
            cantidad > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
            cantidad > std::numeric_limits<std::size_t>::max() / opciones_.dimensiones)
            throw std::invalid_argument("Vista de vectores invalida");
        const auto* inicio = datos.get();
        construir_impl(static_cast<int>(cantidad),
                       [&](int i) { return inicio + std::size_t(i) * opciones_.dimensiones; },
                       std::move(datos), nullptr, progreso);
    }

private:
    template <typename Fila>
    void construir_impl(int n, Fila fila, std::shared_ptr<const float> vista,
                        vamana::DiagnosticoConstruccion* diagnostico,
                        void (*progreso)(int) = nullptr) {
        if (vista)
            for (int i = 0; i < n; ++i)
                if (!std::all_of(fila(i), fila(i) + opciones_.dimensiones,
                                 [](float x) { return std::isfinite(x); }))
                    throw std::invalid_argument("La vista contiene un valor no finito");

        if (opciones_.tipo == tipo_indice::vamana) {
            auto nuevo = std::make_unique<vamana::GrafoVamana>(
                opciones_.dimensiones, opciones_.conectividad);

            for (int i = 0; i < n; ++i) {
                const float* v = fila(i);
                if (vista)
                    nuevo->insertarVista(v);
                else
                    nuevo->insertar(std::vector<float>(v, v + opciones_.dimensiones));
            }

            nuevo->construir(opciones_.expansion_construccion, opciones_.alpha,
                             opciones_.semilla, opciones_.alpha_adaptativo, diagnostico,
                             opciones_.poda_por_ocupacion);

            if (opciones_.reparar_conectividad)
                nuevo->repararConectividad();

            if (opciones_.refinar_inversas) nuevo->prepararInversas();
            vamana_ = std::move(nuevo);
        } else {
            metric_punned_t metrica(opciones_.dimensiones,
                                    metric_kind_t::l2sq_k, scalar_kind_t::f32_k);
            index_dense_config_t config;
            config.connectivity = opciones_.conectividad;
            config.expansion_add = opciones_.expansion_construccion;
            config.expansion_search = opciones_.expansion_busqueda;

            index_dense_t indice = index_dense_t::make(metrica, config);
            indice.reserve(n);

            for (int id = 0; id < n; ++id) {
                auto agregado = indice.add(id, fila(id), index_dense_t::any_thread(), !vista);
                if (!agregado)
                    throw std::runtime_error(agregado.error.what());
                if (progreso && (id + 1) % 10000 == 0)
                    progreso(id + 1);
            }

            hnsw_ = std::make_unique<index_dense_t>(std::move(indice));
        }

        datos_vista_ = std::move(vista);
        cantidad_ = n;
    }

public:
    void preparar_inversas_vamana() {
        if (!vamana_) throw std::logic_error("Primero construye un indice Vamana");
        vamana_->prepararInversas();
    }

    std::vector<int> buscar_vamana(const std::vector<float>& consulta, int k, int expansion,
                                   bool refinar) const {
        if (!vamana_) throw std::logic_error("Primero construye un indice Vamana");
        validar_vector(consulta);
        k = std::min(k, cantidad_);
        if (k < 1 || expansion < k) throw std::invalid_argument("Se requiere expansion >= k >= 1");
        return vamana_->buscar(consulta, k, expansion, refinar);
    }

    int alcanzables_vamana() const {
        if (!vamana_)
            throw std::logic_error("Primero construye un indice Vamana");
        return vamana_->alcanzables();
    }

    int cantidad() const noexcept {
        return cantidad_;
    }

    std::size_t conectividad_base() const {
        if (!cantidad_)
            throw std::logic_error("Primero llama a construir()");
        return hnsw_ ? hnsw_->config().connectivity_base : opciones_.conectividad;
    }

    std::vector<int> buscar(const std::vector<float>& consulta, int k) const {
        if (cantidad_ == 0)
            throw std::logic_error("Primero llama a construir()");
        if (k <= 0)
            throw std::invalid_argument("k debe ser positivo");

        validar_vector(consulta);
        k = std::min(k, cantidad_);

        if (k > opciones_.expansion_busqueda)
            throw std::invalid_argument("La expansion de busqueda debe ser >= k");

        if (opciones_.tipo == tipo_indice::vamana)
            return vamana_->buscar(consulta, k, opciones_.expansion_busqueda, opciones_.refinar_inversas);

        auto resultado = hnsw_->search(consulta.data(), k);
        if (!resultado)
            throw std::runtime_error("Fallo la busqueda en HNSW");

        std::vector<int> ids;
        ids.reserve(resultado.size());
        for (std::size_t i = 0; i < resultado.size(); ++i)
            ids.push_back(static_cast<int>(resultado[i].member.key));
        return ids;
    }
};

} // namespace usearch
} // namespace unum
