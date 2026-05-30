"""
tcc_pipeline.py
===============
Pipeline de Extração e Análise Topológica de Sistemas Autônomos via BGP.

Autor  : Rafael Pessôa de Souza
Curso  : Engenharia Mecatrônica — UFSC / CTJ
Orient.: Dr. Ricardo José Pfitscher

Arquitetura do módulo
─────────────────────
  config.py   →  PipelineConfig  (constantes e parâmetros centralizados)
  cli         →  configurar_pipeline()  (interface interativa)
  persistence →  CsvStore  (leitura/escrita de dados)
  enrichment  →  buscar_nomes_empresas()  (API RIPE NCC com cache)
  extraction  →  processar_topologia()  (Motor 1: MRT → grafo → métricas)
  visualization → gerar_paineis()  (Motor 2: gráficos analíticos)
  __main__    →  orquestrador principal
"""

from __future__ import annotations

import csv
import datetime
import json
import logging
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import networkx as nx
import networkit as nk
import numpy as np
import pandas as pd
import requests
import seaborn as sns
import squarify
import mrtparse
from matplotlib.ticker import PercentFormatter

# ---------------------------------------------------------------------------
# Configuração global de logging (substitui print() + except: pass)
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


# ===========================================================================
# SEÇÃO 1 — CONFIGURAÇÃO CENTRALIZADA
# ===========================================================================

@dataclass
class PipelineConfig:
    """
    Único ponto de verdade para todos os parâmetros do pipeline.
    Altere aqui; nenhuma constante mágica sobrevive fora desta classe.
    """

    # ── Modo de execução ──────────────────────────────────────────────────
    modo_teste: bool = False
    limite_rotas_teste: int = 15_000

    # ── Arquivos de persistência ──────────────────────────────────────────
    csv_tempos: Path = Path("tcc_tempos_execucao.csv")
    csv_ranks:  Path = Path("dados_tcc_ranks.csv")
    csv_gini:   Path = Path("dados_tcc_gini.csv")
    cache_nomes: Path = Path("as_names_cache.json")

    # ── Fontes RouteViews ─────────────────────────────────────────────────
    url_base_v4: str = "http://archive.routeviews.org/bgpdata"
    url_base_v6: str = "http://archive.routeviews.org/route-views6/bgpdata"
    rib_filename_template: str = "rib.{ano}{mes}01.0000.bz2"

    # ── Algoritmo de centralidade ─────────────────────────────────────────
    n_amostras_betweenness: int = 100   # EstimateBetweenness: nº de nós-fonte
    top_k_ranking: int = 100            # posições salvas por snapshot
    top_k_grafo_fisico: int = 50        # nós renderizados no grafo Core-Periphery

    # ── Estimativas de tempo médio (segundos) ────────────────────────────
    tempo_medio_v4_s: float = 400.0
    tempo_medio_v6_s: float = 50.0
    tempo_graficos_s: float = 45.0

    # ── Parâmetros de visualização ────────────────────────────────────────
    dpi_saida: int = 300
    limites_bump: list[int] = field(default_factory=lambda: [3, 5, 10])
    cores_protocolos: list[str] = field(
        default_factory=lambda: ["#1f77b4", "#ff7f0e"]
    )

    # ── Limpeza de nomes de AS ────────────────────────────────────────────
    palavras_ignoradas: frozenset[str] = frozenset(
        {"LLC", "INC", "LTD", "SA", "CORP", "AS", "NETWORK", "NETWORKS", "GMBH"}
    )

    @property
    def limite_rotas(self) -> float:
        return self.limite_rotas_teste if self.modo_teste else float("inf")


# Instância singleton utilizada por todo o módulo.
CFG = PipelineConfig()


# ===========================================================================
# SEÇÃO 2 — PERSISTÊNCIA (CsvStore)
# ===========================================================================

class CsvStore:
    """Gerencia a criação e gravação incremental dos arquivos CSV."""

    # Cabeçalhos canônicos de cada arquivo
    HEADERS: dict[str, list[str]] = {
        "tempos": ["Data_Hora", "Etapa", "Mes", "Protocolo",
                   "Tempo_Segundos", "Tempo_Minutos"],
        "ranks":  ["Mes", "Protocolo", "Posicao", "ASN", "Score_Estimado"],
        "gini":   ["Mes", "Protocolo", "Gini_Index", "Total_Nodes"],
    }

    def __init__(self, cfg: PipelineConfig) -> None:
        self.cfg = cfg
        self._inicializar_arquivos()

    def _inicializar_arquivos(self) -> None:
        """Cria arquivos com cabeçalho se ainda não existirem."""
        mapa = {
            self.cfg.csv_tempos: self.HEADERS["tempos"],
            self.cfg.csv_ranks:  self.HEADERS["ranks"],
            self.cfg.csv_gini:   self.HEADERS["gini"],
        }
        for caminho, cabecalho in mapa.items():
            if not caminho.exists():
                self._escrever_linha(caminho, cabecalho, mode="w")

    @staticmethod
    def _escrever_linha(caminho: Path, linha: list[Any], mode: str = "a") -> None:
        with caminho.open(mode=mode, newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(linha)

    def registrar_tempo(
        self, etapa: str, mes: str, protocolo: str, inicio: float, fim: float
    ) -> None:
        duracao_s = fim - inicio
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._escrever_linha(
            self.cfg.csv_tempos,
            [timestamp, etapa, mes, protocolo,
             round(duracao_s, 2), round(duracao_s / 60.0, 4)],
        )

    def registrar_gini(
        self, mes: str, protocolo: str, gini: float, total_nos: int
    ) -> None:
        self._escrever_linha(
            self.cfg.csv_gini,
            [mes, protocolo, round(gini, 4), total_nos],
        )

    def registrar_ranking(
        self, mes: str, protocolo: str, ranking: list[tuple[int, float]],
        mapa_nos: dict[int, str]
    ) -> None:
        with self.cfg.csv_ranks.open(mode="a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            for posicao, (node_id, score) in enumerate(
                ranking[: self.cfg.top_k_ranking], start=1
            ):
                asn = mapa_nos.get(node_id, "Desconhecido")
                writer.writerow([mes, protocolo, posicao, asn, round(score, 6)])

    def carregar_extraidos(self) -> set[tuple[str, str]]:
        """Retorna o conjunto (mes, protocolo) já processados (checkpoint)."""
        extraidos: set[tuple[str, str]] = set()
        if not self.cfg.csv_gini.exists():
            return extraidos
        try:
            with self.cfg.csv_gini.open(encoding="utf-8") as fh:
                reader = csv.reader(fh)
                next(reader, None)  # pula cabeçalho
                for row in reader:
                    if len(row) >= 2:
                        extraidos.add((row[0], row[1]))
        except Exception as exc:
            log.warning("Falha ao ler checkpoint de Gini: %s", exc)
        return extraidos


# ===========================================================================
# SEÇÃO 3 — INTERFACE DE LINHA DE COMANDO (CLI)
# ===========================================================================

def _parsear_intervalo(texto: str) -> list[int]:
    """
    Converte strings como '2021, 2023, 2024-2026' numa lista de inteiros.
    Lança ValueError se a entrada for inválida.
    """
    resultado: list[int] = []
    for parte in texto.split(","):
        parte = parte.strip()
        if not parte:
            continue
        if "-" in parte:
            extremos = parte.split("-")
            if len(extremos) != 2 or not all(e.strip().isdigit() for e in extremos):
                raise ValueError(f"Intervalo inválido: '{parte}'")
            inicio, fim = int(extremos[0].strip()), int(extremos[1].strip())
            resultado.extend(range(inicio, fim + 1))
        elif parte.isdigit():
            resultado.append(int(parte))
        else:
            raise ValueError(f"Token não reconhecido: '{parte}'")
    return sorted(set(resultado))


def _estimar_tempo(
    n_meses: int,
    protocolos: list[str],
    cfg: PipelineConfig,
    csv_tempos: Path,
) -> tuple[int, int, int]:
    """Estima horas, minutos e segundos da execução com base no histórico."""
    t_v4 = cfg.tempo_medio_v4_s
    t_v6 = cfg.tempo_medio_v6_s

    if csv_tempos.exists():
        try:
            df_t = pd.read_csv(csv_tempos)
            if not df_t.empty:
                v4 = df_t[
                    df_t["Etapa"].str.contains("1. Extracao", na=False)
                    & (df_t["Protocolo"] == "IPv4")
                ]["Tempo_Segundos"]
                v6 = df_t[
                    df_t["Etapa"].str.contains("1. Extracao", na=False)
                    & (df_t["Protocolo"] == "IPv6")
                ]["Tempo_Segundos"]
                if not v4.empty:
                    t_v4 = float(v4.mean())
                if not v6.empty:
                    t_v6 = float(v6.mean())
        except Exception as exc:
            log.debug("Não foi possível ler histórico de tempos: %s", exc)

    total_s = 0.0
    if "IPv4" in protocolos:
        total_s += t_v4 * n_meses
    if "IPv6" in protocolos:
        total_s += t_v6 * n_meses
    total_s += cfg.tempo_graficos_s

    horas = int(total_s // 3600)
    minutos = int((total_s % 3600) // 60)
    segundos = int(total_s % 60)
    return horas, minutos, segundos


def configurar_pipeline(cfg: PipelineConfig) -> tuple[list[str], list[str], bool]:
    """
    Interface interativa de configuração.
    Retorna (matriz_meses, protocolos, plotar_historico_global).
    """
    os.system("cls" if os.name == "nt" else "clear")
    sep = "=" * 70
    print(sep)
    print("   MOTOR BGP DE EXTRAÇÃO E ANÁLISE — TCC RAFAEL PESSÔA DE SOUZA")
    print(sep)

    # ── Anos ──────────────────────────────────────────────────────────────
    while True:
        try:
            anos = _parsear_intervalo(
                input("\n1. Quais ANOS deseja processar? (Ex: 2021, 2023, 2024-2026)\n> ")
            )
            if anos:
                break
            print("   [!] Informe ao menos um ano.")
        except ValueError as exc:
            print(f"   [!] Entrada inválida: {exc}. Tente novamente.")

    # ── Meses ─────────────────────────────────────────────────────────────
    while True:
        try:
            raw = input(
                "\n2. Quais MESES? (Ex: 1, 5, 10 ou 1-6 ou [T]ODOS)\n> "
            ).strip().upper()
            meses = list(range(1, 13)) if raw in ("T", "TODOS") else _parsear_intervalo(raw)
            if meses:
                break
            print("   [!] Informe ao menos um mês.")
        except ValueError as exc:
            print(f"   [!] Entrada inválida: {exc}. Tente novamente.")

    # ── Protocolo ─────────────────────────────────────────────────────────
    raw_prot = input(
        "\n3. Qual PROTOCOLO? (IPv4 [4], IPv6 [6] ou [T]ODOS)\n> "
    ).strip().upper()
    prot_map = {
        "IPV4": ["IPv4"], "V4": ["IPv4"], "4": ["IPv4"],
        "IPV6": ["IPv6"], "V6": ["IPv6"], "6": ["IPv6"],
    }
    protocolos = prot_map.get(raw_prot, ["IPv4", "IPv6"])

    # ── Escopo de gráficos ────────────────────────────────────────────────
    raw_esc = input(
        "\n4. Escopo dos Gráficos: [T]odos os dados históricos ou [A]penas a seleção? (T/A)\n> "
    ).strip().upper()
    plotar_historico_global = raw_esc != "A"

    # ── Resumo e estimativa ───────────────────────────────────────────────
    matriz = [f"{a}.{str(m).zfill(2)}" for a in anos for m in meses]

    store = CsvStore(cfg)
    extraidos = store.carregar_extraidos()
    ja_extraidos = sum(
        1 for m in matriz for p in protocolos if (m, p) in extraidos
    )
    pendentes = max(0, len(matriz) - ja_extraidos // max(len(protocolos), 1))
    h, mi, s = _estimar_tempo(pendentes, protocolos, cfg, cfg.csv_tempos)

    print(f"\n{sep}")
    print("RESUMO DA OPERAÇÃO:")
    print(f"  · Alvos de extração : {len(matriz)} meses programados")
    print(f"  · Protocolos        : {', '.join(protocolos)}")
    print(f"  · Escopo gráficos   : {'Histórico Completo' if plotar_historico_global else 'Apenas Seleção'}")
    print(f"  · Cache (já prontos): {ja_extraidos} rotinas")
    if ja_extraidos == len(matriz) * len(protocolos):
        print("  · Tempo estimado    : < 1 minuto (apenas geração de gráficos)")
    else:
        print(f"  · Tempo estimado    : {h}h {mi}min {s}s")
    print(sep)

    confirma = input("\nIniciar execução com estes parâmetros? (S/N)\n> ").strip().upper()
    if confirma != "S":
        log.info("Operação cancelada pelo usuário.")
        sys.exit(0)

    return matriz, protocolos, plotar_historico_global


# ===========================================================================
# SEÇÃO 4 — ENRIQUECIMENTO (API RIPE NCC)
# ===========================================================================

def buscar_nomes_empresas(
    lista_asns: list[str | int], cfg: PipelineConfig
) -> dict[str, str]:
    """
    Consulta a API RIPE NCC Stat para resolver ASN → nome de organização.
    Utiliza cache JSON para evitar requisições redundantes.
    """
    nomes: dict[str, str] = {}
    if cfg.cache_nomes.exists():
        try:
            nomes = json.loads(cfg.cache_nomes.read_text(encoding="utf-8"))
        except Exception as exc:
            log.warning("Cache de nomes corrompido, reinicializando: %s", exc)

    novos = 0
    for asn in lista_asns:
        chave = str(asn)
        if chave == "Desconhecido" or (
            chave in nomes and nomes[chave] != "ISP Desconhecido"
        ):
            continue

        nome_resolvido = _resolver_asn(chave, cfg)
        nomes[chave] = nome_resolvido
        novos += 1

    if novos > 0:
        cfg.cache_nomes.write_text(
            json.dumps(nomes, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        log.info("Cache de nomes atualizado: +%d entradas.", novos)

    return nomes


def _resolver_asn(asn: str, cfg: PipelineConfig) -> str:
    """Tenta resolver o nome de um único ASN via RIPE NCC."""
    endpoints = [
        f"https://stat.ripe.net/data/as-overview/data.json?resource=AS{asn}",
        f"https://stat.ripe.net/data/as-names/data.json?resource=AS{asn}",
    ]
    holder = ""
    for url in endpoints:
        try:
            resp = requests.get(url, timeout=5)
            resp.raise_for_status()
            dados = resp.json().get("data", {})
            holder = dados.get("holder", "") or dados.get("names", {}).get(asn, "")
            if holder:
                break
        except requests.RequestException as exc:
            log.debug("Falha ao consultar RIPE para AS%s: %s", asn, exc)

    if not holder:
        return f"AS {asn}"

    palavras = [
        "".join(c for c in w if c.isalpha()).upper()
        for w in holder.replace(",", " ").replace("-", " ").split()
    ]
    palavras_limpas = [
        p for p in palavras if p and p not in cfg.palavras_ignoradas
    ]
    nome_final = " ".join(dict.fromkeys(palavras_limpas)[:2])
    return nome_final if nome_final else holder.upper()[:15]


# ===========================================================================
# SEÇÃO 5 — ANÁLISE ESTATÍSTICA
# ===========================================================================

def calcular_gini(scores: list[float]) -> float:
    """
    Coeficiente de Gini para um vetor de scores de centralidade.
    Retorna 0.0 se o vetor for vazio ou nulo.
    """
    arr = np.sort(np.asarray(scores, dtype=np.float64))
    if arr.size == 0 or arr.sum() == 0:
        return 0.0
    idx = np.arange(1, arr.size + 1)
    return float(
        np.sum((2 * idx - arr.size - 1) * arr) / (arr.size * arr.sum())
    )


# ===========================================================================
# SEÇÃO 6 — MOTOR 1: EXTRAÇÃO, MODELAGEM E CÁLCULO DE CENTRALIDADE
# ===========================================================================

def _construir_url(mes_str: str, protocolo: str, cfg: PipelineConfig) -> str:
    """Monta a URL do arquivo RIB no repositório RouteViews."""
    ano, mes = mes_str.split(".")
    base = cfg.url_base_v4 if protocolo == "IPv4" else cfg.url_base_v6
    nome_arquivo = cfg.rib_filename_template.format(ano=ano, mes=mes)
    return f"{base}/{mes_str}/RIBS/{nome_arquivo}"


def _download_rib(url: str, destino: Path) -> bool:
    """
    Faz download do arquivo RIB via wget.
    Retorna True em caso de sucesso, False se o arquivo for inválido.
    """
    resultado = subprocess.run(
        ["wget", "-q", str(url), "-O", str(destino)],
        capture_output=True,
    )
    if resultado.returncode != 0:
        log.warning("wget falhou (código %d) para: %s", resultado.returncode, url)
        return False

    tamanho_minimo = 500  # bytes — arquivos menores indicam erro ou stub vazio
    if not destino.exists() or destino.stat().st_size < tamanho_minimo:
        log.warning("Arquivo ausente ou corrompido em: %s", url)
        destino.unlink(missing_ok=True)
        return False

    return True


def _descompactar_bz2(caminho: Path) -> Path | None:
    """Descompacta arquivo .bz2 e retorna o Path do arquivo descompactado."""
    resultado = subprocess.run(
        ["bunzip2", "-f", "-q", str(caminho)], capture_output=True
    )
    if resultado.returncode != 0:
        log.error("bunzip2 falhou para %s: %s", caminho, resultado.stderr.decode())
        return None
    return caminho.with_suffix("")  # remove '.bz2'


def _parsear_mrt(caminho_mrt: Path, cfg: PipelineConfig) -> tuple[nk.Graph, dict[str, int]]:
    """
    Lê o arquivo MRT e constrói o grafo de Sistemas Autônomos (NetworKit).

    Retorna:
        grafo_as   — grafo direcionado NetworKit
        mapa_nos   — dicionário ASN_str → node_id
    """
    grafo_as = nk.Graph(directed=True)
    mapa_nos: dict[str, int] = {}
    total = 0
    limite = cfg.limite_rotas

    for entrada in mrtparse.Reader(str(caminho_mrt)):
        if total >= limite:
            break
        try:
            dados = entrada.data
            if "rib_entries" in dados:
                for rib in dados["rib_entries"]:
                    for attr in rib.get("path_attributes", []):
                        if "type" not in attr or 2 not in attr["type"]:
                            continue
                        for segmento in attr.get("value", []):
                            as_path = segmento.get("value", [])
                            for i in range(len(as_path) - 1):
                                origem = str(as_path[i])
                                destino = str(as_path[i + 1])
                                if origem not in mapa_nos:
                                    mapa_nos[origem] = grafo_as.addNode()
                                if destino not in mapa_nos:
                                    mapa_nos[destino] = grafo_as.addNode()
                                grafo_as.addEdge(
                                    mapa_nos[origem], mapa_nos[destino]
                                )
        except Exception as exc:
            log.debug("Erro ao parsear entrada MRT: %s", exc)

        total += 1
        passo = 1_000 if cfg.modo_teste else 100_000
        if total % passo == 0:
            print(".", end="", flush=True)

    print()  # quebra de linha após os pontos de progresso
    return grafo_as, mapa_nos


def processar_topologia(
    mes_str: str, protocolo: str, cfg: PipelineConfig, store: CsvStore
) -> None:
    """
    Orquestra o pipeline de um único snapshot (mês × protocolo):
      1. Download do RIB
      2. Descompressão
      3. Parsing MRT → grafo NetworKit
      4. Cálculo de Centralidade de Intermediação + Gini
      5. Persistência dos resultados
      6. Renderização do Grafo Físico Core-Periphery
    """
    log.info("[%s — %s] Iniciando extração.", mes_str, protocolo)

    url = _construir_url(mes_str, protocolo, cfg)
    sufixo = "v4" if protocolo == "IPv4" else "v6"
    arquivo_bz2 = Path(f"rib_{sufixo}.bz2")

    # ── Download ──────────────────────────────────────────────────────────
    if not _download_rib(url, arquivo_bz2):
        log.warning("[%s — %s] RIB indisponível. Pulando snapshot.", mes_str, protocolo)
        return

    # ── Descompressão ─────────────────────────────────────────────────────
    arquivo_mrt = _descompactar_bz2(arquivo_bz2)
    if arquivo_mrt is None or not arquivo_mrt.exists():
        log.error("[%s — %s] Falha na descompressão.", mes_str, protocolo)
        return

    # ── Extração e modelagem ──────────────────────────────────────────────
    t_ext_ini = time.time()
    grafo_as, mapa_nos = _parsear_mrt(arquivo_mrt, cfg)
    t_ext_fim = time.time()
    store.registrar_tempo("1. Extracao e Montagem", mes_str, protocolo, t_ext_ini, t_ext_fim)

    # ── Limpeza do arquivo temporário ─────────────────────────────────────
    arquivo_mrt.unlink(missing_ok=True)

    n_nos = grafo_as.numberOfNodes()
    if n_nos == 0:
        log.warning("[%s — %s] Grafo vazio após parsing. Nenhuma rota extraída.", mes_str, protocolo)
        return

    log.info("[%s — %s] Grafo: %d nós, %d arestas.", mes_str, protocolo, n_nos, grafo_as.numberOfEdges())

    # ── Cálculo de centralidade ───────────────────────────────────────────
    t_math_ini = time.time()
    estimador = nk.centrality.EstimateBetweenness(
        grafo_as, cfg.n_amostras_betweenness, normalized=True, parallel=True
    )
    estimador.run()
    ranking: list[tuple[int, float]] = estimador.ranking()
    t_math_fim = time.time()
    store.registrar_tempo("2. Calculo Matematico", mes_str, protocolo, t_math_ini, t_math_fim)

    # ── Gini ──────────────────────────────────────────────────────────────
    scores = [s for _, s in ranking]
    gini = calcular_gini(scores)
    store.registrar_gini(mes_str, protocolo, gini, n_nos)
    log.info("[%s — %s] Gini = %.4f", mes_str, protocolo, gini)

    # ── Persistência do ranking ───────────────────────────────────────────
    mapa_invertido = {v: k for k, v in mapa_nos.items()}
    store.registrar_ranking(mes_str, protocolo, ranking, mapa_invertido)

    # ── Grafo Físico Core-Periphery ───────────────────────────────────────
    t_plot_ini = time.time()
    _renderizar_grafo_fisico(mes_str, protocolo, ranking, mapa_invertido, cfg)
    t_plot_fim = time.time()
    store.registrar_tempo("3. Renderizacao Grafo Fisico", mes_str, protocolo, t_plot_ini, t_plot_fim)


# ===========================================================================
# SEÇÃO 7 — MOTOR 2: VISUALIZAÇÃO ANALÍTICA (STORYTELLING)
# ===========================================================================

# ── Utilitários de formatação ─────────────────────────────────────────────

_MESES_ABREV = ["Jan", "Fev", "Mar", "Abr", "Mai", "Jun",
                "Jul", "Ago", "Set", "Out", "Nov", "Dez"]

def _mes_label(mes_str: str) -> str:
    """'2024.06' → 'Jun/24'"""
    ano, mes = mes_str.split(".")
    return f"{_MESES_ABREV[int(mes) - 1]}/{ano[-2:]}"


def _normalizar_mes(valor: str) -> str:
    """Corrige meses com zero ausente: '2024.1' → '2024.01'"""
    partes = str(valor).split(".")
    if len(partes) == 2 and len(partes[1]) == 1:
        return f"{partes[0]}.0{partes[1]}"
    return str(valor)


# ── Renderização do Grafo Físico (chamada pelo Motor 1) ───────────────────

def _renderizar_grafo_fisico(
    mes_str: str,
    protocolo: str,
    ranking: list[tuple[int, float]],
    mapa_invertido: dict[int, str],
    cfg: PipelineConfig,
) -> None:
    """Gráfico Core-Periphery dos top-K ASes do snapshot."""
    top_k = cfg.top_k_grafo_fisico
    top_ids = {n for n, _ in ranking[:top_k]}
    top_asns = [mapa_invertido.get(n, str(n)) for n in top_ids]

    dic_nomes = buscar_nomes_empresas(top_asns, cfg)

    # Mapeamento ordinal para rótulos compactos no grafo
    legenda_map: dict[str, str] = {
        mapa_invertido.get(n, str(n)): str(i)
        for i, (n, _) in enumerate(ranking[:top_k], start=1)
    }

    G = nx.Graph()
    tamanhos_nos: dict[str, float] = {}
    for n, s in ranking[:top_k]:
        asn = mapa_invertido.get(n, str(n))
        G.add_node(asn, size=max(50.0, (s ** 0.5) * 50_000))
        tamanhos_nos[asn] = G.nodes[asn]["size"]

    # Adiciona apenas arestas entre os top-K
    for u_id, v_id, *_ in (
        (u, v) for u, v in
        [(u, v) for u in top_ids for v in top_ids if u < v]
        if u_id in top_ids and v_id in top_ids
    ):
        u_asn = mapa_invertido.get(u_id)
        v_asn = mapa_invertido.get(v_id)
        if u_asn and v_asn:
            G.add_edge(u_asn, v_asn)

    fig, ax = plt.subplots(figsize=(20, 16))
    pos = nx.spring_layout(G, k=0.4, iterations=50, seed=42)
    node_sizes = [tamanhos_nos.get(n, 50) for n in G.nodes()]

    nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color="#ff7f0e",
                           alpha=0.9, edgecolors="white", linewidths=2, ax=ax)
    nx.draw_networkx_edges(G, pos, alpha=0.15, edge_color="black", ax=ax)
    nx.draw_networkx_labels(
        G, pos,
        {n: legenda_map[n] for n in G.nodes()},
        font_size=10, font_weight="bold", ax=ax,
    )

    # Legenda em duas colunas
    metade = top_k // 2
    for col, (inicio, fim, offset_x) in enumerate(
        [(0, metade, 1.02), (metade, top_k, 1.18)]
    ):
        texto = f"AS : Empresas (Top {inicio + 1}–{fim})\n\n"
        for i, (n, _) in enumerate(ranking[inicio:fim], start=inicio + 1):
            asn = mapa_invertido.get(n, str(n))
            texto += f"{i} - {asn} : {dic_nomes.get(asn, f'AS {asn}')}\n"
        ax.text(
            offset_x, 0.95, texto, transform=ax.transAxes, fontsize=10,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=1", facecolor="#f8f9fa",
                      edgecolor="lightgray", alpha=0.9),
        )

    ax.set_title(
        f"Topologia do Núcleo da Internet — {protocolo}\n"
        f"(Top {top_k} redes em {_mes_label(mes_str)})",
        fontsize=18, fontweight="bold", pad=20,
    )
    ax.axis("off")

    saida = Path(f"tcc_01_Grafo_Fisico_{protocolo}_{mes_str.replace('.', '_')}.png")
    fig.savefig(saida, dpi=cfg.dpi_saida, bbox_inches="tight")
    plt.close(fig)
    log.info("Salvo: %s", saida)


# ── Visualizações do Motor 2 ──────────────────────────────────────────────

def _plot_bump_chart(
    df_ranks: pd.DataFrame,
    protocolo: str,
    limite_top: int,
    dic_nomes: dict[str, str],
    cfg: PipelineConfig,
    ano: str | None = None,
) -> None:
    """
    Gera um Bump Chart de evolução de ranking para IPv6.
    Se `ano` for fornecido, filtra apenas aquele ano.
    """
    df_filtro = df_ranks[
        (df_ranks["Posicao"] <= limite_top) & (df_ranks["Protocolo"] == protocolo)
    ]
    if ano:
        df_filtro = df_filtro[df_filtro["Ano"] == ano]
    if df_filtro.empty:
        return

    max_linhas = {3: 7, 5: 10, 10: 15}.get(limite_top, 10)
    largura = 16 if ano else 28

    df_pivot = df_filtro.pivot(index="Data_Plot", columns="ASN", values="Posicao")
    df_pivot = df_pivot.fillna(limite_top + 1)
    asns_visiveis = sorted(
        [a for a in df_pivot.columns if df_pivot[a].min() <= limite_top],
        key=lambda a: df_pivot[a].mean(),
    )[:max_linhas]

    cores = sns.color_palette("tab10")
    marcadores = ["o", "^", "s", "D", "v", "p", "h", "*"]

    fig, ax = plt.subplots(figsize=(largura, 9))
    for i, asn in enumerate(asns_visiveis):
        nome = dic_nomes.get(str(asn), f"AS {asn}")
        ax.plot(
            df_pivot.index, df_pivot[asn],
            color=cores[i % len(cores)],
            marker=marcadores[(i // len(cores)) % len(marcadores)],
            markersize=8 if not ano else 10,
            linewidth=3,
            label=f"{asn} : {nome}",
        )

    ax.invert_yaxis()
    ax.set_yticks(range(1, limite_top + 2))
    ax.set_yticklabels(
        [str(i) for i in range(1, limite_top + 1)] + [f"Fora do Top {limite_top}"]
    )

    locator = mdates.MonthLocator(interval=1) if ano else mdates.MonthLocator(bymonth=[1, 3, 5, 7, 9, 11])
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b/%y"))
    plt.xticks(rotation=45, ha="right")

    titulo_periodo = f"({ano})" if ano else "Histórico"
    ax.set_title(
        f"Dinâmica de Poder {titulo_periodo}: Evolução do Ranking BGP {protocolo} (Top {limite_top})",
        fontsize=18, fontweight="bold", pad=20,
    )
    ax.set_xlabel("Período de Extração", fontsize=14, labelpad=15)
    ax.set_ylabel("Posição no Ranking", fontsize=14, labelpad=15)
    plt.subplots_adjust(right=0.75 if ano else 0.85)
    ax.legend(title="AS : Empresas", bbox_to_anchor=(1.02, 1),
              loc="upper left", fontsize=10)

    sufixo = f"{ano}_" if ano else "Historico_"
    nome_arquivo = f"tcc_02_BumpChart_{protocolo}_{sufixo}Top{limite_top}.png"
    fig.savefig(nome_arquivo, dpi=cfg.dpi_saida, bbox_inches="tight")
    plt.close(fig)
    log.info("Salvo: %s", nome_arquivo)


def _plot_gini_historico(
    df_gini: pd.DataFrame, cfg: PipelineConfig
) -> None:
    """Série temporal do Coeficiente de Gini (IPv4 × IPv6)."""
    fig, ax = plt.subplots(figsize=(28, 8))
    sns.lineplot(
        data=df_gini, x="Data_Plot", y="Gini_Index", hue="Protocolo",
        marker="s", markersize=10, linewidth=3,
        palette=cfg.cores_protocolos, ax=ax,
    )
    ax.set_title(
        "Nível Histórico de Centralidade da Internet (Índice de Gini)",
        fontsize=16, fontweight="bold", pad=15,
    )
    ax.set_xlabel("Período de Extração", fontsize=14)
    ax.set_ylabel("Coeficiente de Gini", fontsize=14)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 3, 5, 7, 9, 11]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b/%y"))
    plt.xticks(rotation=45, ha="right", fontsize=10)
    ax.set_ylim(0.97, 1.00)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=2))
    plt.subplots_adjust(right=0.85)
    ax.legend(title="Protocolo", bbox_to_anchor=(1.01, 1),
              loc="upper left", fontsize=12)
    fig.savefig("tcc_03_Indice_Gini_Centralidade.png", dpi=cfg.dpi_saida, bbox_inches="tight")
    plt.close(fig)
    log.info("Salvo: tcc_03_Indice_Gini_Centralidade.png")


def _plot_barras_centralidade(
    df_ranks: pd.DataFrame,
    dic_nomes: dict[str, str],
    cfg: PipelineConfig,
) -> None:
    """Gráfico de barras de Discrepância de Centralidade (top-5 por mês)."""
    for mes_dt in df_ranks["Data_Plot"].dropna().unique():
        df_mes = df_ranks[
            (df_ranks["Data_Plot"] == mes_dt) & (df_ranks["Posicao"] <= 5)
        ].copy()
        if df_mes.empty:
            continue

        mes_fmt = pd.to_datetime(mes_dt).strftime("%b/%y")
        df_mes["Centralidade_%"] = df_mes["Score_Estimado"] * 100
        df_mes["ASN_Str"] = df_mes["ASN"].astype(str)

        texto_empresas = "AS : Empresas\n\n" + "\n".join(
            f"{asn} : {dic_nomes.get(asn, f'AS {asn}')}"
            for asn in df_mes["ASN_Str"].unique()
        )

        fig, ax = plt.subplots(figsize=(13, 7))
        sns.barplot(
            data=df_mes, x="ASN_Str", y="Centralidade_%", hue="Protocolo",
            palette=cfg.cores_protocolos, ax=ax,
        )
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=2))
        ax.set_ylim(0, 5)
        ax.set_title(f"Discrepância de Centralidade\n(Extração: {mes_fmt})",
                     fontsize=16, fontweight="bold", pad=15)
        ax.set_xlabel("Sistemas Autônomos Dominantes (Top 5)", fontsize=14, labelpad=15)
        ax.set_ylabel("Centralidade de Intermediação (%)", fontsize=14)
        ax.legend(title="Arquitetura", bbox_to_anchor=(1.02, 1), loc="upper left")
        ax.text(
            1.02, 0.75, texto_empresas, transform=ax.transAxes, fontsize=11,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=1", facecolor="#f8f9fa",
                      edgecolor="lightgray", alpha=0.9),
        )
        plt.tight_layout()

        nome_arquivo = f"tcc_04_Comparativo_Barra_{pd.to_datetime(mes_dt).strftime('%Y_%m')}.png"
        fig.savefig(nome_arquivo, dpi=cfg.dpi_saida, bbox_inches="tight")
        plt.close(fig)


def _plot_performance_computacional(
    df_tempos: pd.DataFrame, cfg: PipelineConfig
) -> None:
    """Gráfico de escala logarítmica: tempo de extração vs tempo de cálculo."""
    df_filtro = df_tempos[
        df_tempos["Etapa"].str.contains("1. Extracao|2. Calculo", case=False, na=False)
    ].copy()
    if df_filtro.empty:
        log.warning("Sem dados de tempo para gerar gráfico de performance.")
        return

    df_filtro["Data_Plot"] = pd.to_datetime(
        df_filtro["Mes"].astype(str).apply(lambda x: f"{float(x):.2f}"),
        format="%Y.%m", errors="coerce",
    )
    df_filtro["Tempo_Metrica"] = np.where(
        df_filtro["Etapa"].str.contains("1. Extracao", case=False),
        df_filtro["Tempo_Minutos"],
        df_filtro["Tempo_Segundos"],
    )
    df_agg = (
        df_filtro.groupby(["Data_Plot", "Etapa"], sort=False)["Tempo_Metrica"]
        .sum()
        .reset_index()
        .sort_values("Data_Plot")
    )
    df_agg["Etapa"] = df_agg["Etapa"].apply(
        lambda x: "Extração (Minutos)" if "1" in str(x) else "Cálculo Matemático (Segundos)"
    )

    fig, ax = plt.subplots(figsize=(28, 8))
    sns.lineplot(
        data=df_agg, x="Data_Plot", y="Tempo_Metrica", hue="Etapa",
        marker="o", linewidth=2, palette="viridis", ax=ax,
    )
    ax.set_yscale("log")
    ax.set_title(
        "Performance do Algoritmo: Extração vs Matemática BGP (Escala Logarítmica)",
        fontsize=16, fontweight="bold", pad=15,
    )
    ax.set_xlabel("Período de Extração", fontsize=14)
    ax.set_ylabel("Tempo de Execução (Log₁₀)", fontsize=14)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 3, 5, 7, 9, 11]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b/%y"))
    plt.xticks(rotation=45, ha="right", fontsize=10)
    plt.subplots_adjust(right=0.85)
    ax.legend(title="Processo Interno", bbox_to_anchor=(1.02, 1), loc="upper left")

    media_ext = df_filtro[df_filtro["Etapa"].str.contains("1. Extracao", case=False)]["Tempo_Minutos"].mean()
    media_calc = df_filtro[df_filtro["Etapa"].str.contains("2. Calculo", case=False)]["Tempo_Segundos"].mean()
    ax.text(
        1.02, 0.40,
        f"Média por Mês:\nExtração = {media_ext:.2f} min\nCálculo = {media_calc:.2f} seg",
        transform=ax.transAxes, fontsize=11, verticalalignment="top",
        bbox=dict(boxstyle="round,pad=1", facecolor="#f8f9fa",
                  edgecolor="lightgray", alpha=0.9),
    )
    fig.savefig("tcc_05_Metodologia_Poder_Computacional.png", dpi=cfg.dpi_saida, bbox_inches="tight")
    plt.close(fig)
    log.info("Salvo: tcc_05_Metodologia_Poder_Computacional.png")


def _plot_treemaps(
    df_ranks: pd.DataFrame,
    protocolos: list[str],
    dic_nomes: dict[str, str],
    cfg: PipelineConfig,
) -> None:
    """Treemaps sazonais de concentração de centralidade."""
    for mes_dt in df_ranks["Data_Plot"].dropna().unique():
        mes_fmt = pd.to_datetime(mes_dt).strftime("%b/%y")
        for protocolo in protocolos:
            df_tree = df_ranks[
                (df_ranks["Data_Plot"] == mes_dt)
                & (df_ranks["Protocolo"] == protocolo)
                & (df_ranks["Score_Estimado"] > 1e-7)
            ].head(20).copy()
            if df_tree.empty:
                continue

            df_tree["Nome"] = df_tree["ASN"].astype(str).map(dic_nomes)
            tamanhos = (df_tree["Score_Estimado"] * 100).values
            rotulos = [
                f"{nome}\nAS {asn}\n{score:.2f}%"
                for nome, asn, score in zip(df_tree["Nome"], df_tree["ASN"], tamanhos)
            ]

            fig, ax = plt.subplots(figsize=(16, 10))
            squarify.plot(
                sizes=tamanhos, label=rotulos,
                color=sns.color_palette("flare", len(df_tree)),
                alpha=0.8, text_kwargs={"fontsize": 10, "fontweight": "bold"},
                ax=ax,
            )
            ax.set_title(
                f"Treemap: A Fatia de Centralidade {protocolo} ({mes_fmt})",
                fontsize=18, fontweight="bold", pad=20,
            )
            ax.axis("off")
            plt.tight_layout()

            nome_arquivo = f"tcc_06_Treemap_{protocolo}_{pd.to_datetime(mes_dt).strftime('%Y_%m')}.png"
            fig.savefig(nome_arquivo, dpi=cfg.dpi_saida, bbox_inches="tight")
            plt.close(fig)


def _plot_gini_anual(
    df_gini: pd.DataFrame, cfg: PipelineConfig
) -> None:
    """Barras agrupadas com média anual do Gini."""
    df_anual = (
        df_gini.dropna(subset=["Gini_Index"])
        .groupby(["Ano", "Protocolo"])["Gini_Index"]
        .mean()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(16, 8))
    sns.barplot(
        data=df_anual, x="Ano", y="Gini_Index", hue="Protocolo",
        palette=cfg.cores_protocolos, ax=ax,
    )
    ax.set_title(
        "Evolução Anual da Centralidade BGP (Média do Índice de Gini)",
        fontsize=16, fontweight="bold", pad=15,
    )
    ax.set_xlabel("Ano Avaliado", fontsize=14)
    ax.set_ylabel("Coeficiente de Gini Médio", fontsize=14)
    ax.set_ylim(0.97, 1.00)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=2))
    ax.legend(title="Arquitetura", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    fig.savefig("tcc_07_Comparativo_Anual_Gini.png", dpi=cfg.dpi_saida, bbox_inches="tight")
    plt.close(fig)
    log.info("Salvo: tcc_07_Comparativo_Anual_Gini.png")


def _plot_grafo_sintetico(
    df_dados: pd.DataFrame,
    top_n: int,
    titulo: str,
    arquivo_saida: str,
    dic_nomes: dict[str, str],
    cfg: PipelineConfig,
) -> None:
    """Grafo sintético fully-connected entre os top-N ASes históricos/anuais."""
    top_nos = df_dados.nlargest(top_n, "Score_Estimado").reset_index(drop=True)
    if top_nos.empty:
        return

    G = nx.complete_graph(len(top_nos))
    labels: dict[int, str] = {}
    sizes: list[float] = []
    texto_ranking = f"Ranking de Centralidade (Top {top_n}):\n\n"

    for idx, row in top_nos.iterrows():
        asn_str = str(row["ASN"])
        nome = dic_nomes.get(asn_str, f"AS {asn_str}")
        labels[idx] = f"{idx + 1}º\nAS {asn_str}"
        sizes.append(max(3_000.0, float(row["Score_Estimado"]) * 300_000))
        texto_ranking += f"{idx + 1}º - AS {asn_str} : {nome}\n"

    fig = plt.figure(figsize=(18, 12))
    ax = fig.add_axes([0.05, 0.05, 0.60, 0.82])
    pos = nx.spring_layout(G, seed=42)
    nx.draw(
        G, pos, with_labels=True, labels=labels,
        node_size=sizes, node_color="#ff7f0e",
        alpha=0.9, edge_color="gray", width=1.5,
        font_size=10, font_weight="bold", ax=ax,
    )
    ax.text(
        1.10, 1.00, texto_ranking, transform=ax.transAxes, fontsize=12,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=1", facecolor="#f8f9fa",
                  edgecolor="lightgray", alpha=0.9),
    )
    ax.set_title(titulo, fontsize=18, fontweight="bold", pad=20)
    fig.savefig(arquivo_saida, dpi=cfg.dpi_saida)
    plt.close(fig)
    log.info("Salvo: %s", arquivo_saida)


def gerar_paineis(
    matriz_alvos: list[str],
    protocolos: list[str],
    plotar_historico_global: bool,
    cfg: PipelineConfig,
) -> None:
    """
    Motor 2: lê os CSVs produzidos pelo Motor 1 e gera todos os painéis
    analíticos do TCC.
    """
    log.info("Carregando dados para geração de painéis analíticos...")

    try:
        df_ranks = pd.read_csv(cfg.csv_ranks, dtype={"Mes": str})
        df_gini  = pd.read_csv(cfg.csv_gini,  dtype={"Mes": str})
        df_tempos = pd.read_csv(cfg.csv_tempos)
    except FileNotFoundError as exc:
        log.error("CSV de entrada não encontrado: %s", exc)
        return

    # Normaliza formato de mês
    df_ranks["Mes"] = df_ranks["Mes"].apply(_normalizar_mes)
    df_gini["Mes"]  = df_gini["Mes"].apply(_normalizar_mes)

    # Filtra pelo escopo selecionado pelo usuário
    if not plotar_historico_global:
        df_ranks = df_ranks[
            df_ranks["Mes"].isin(matriz_alvos) & df_ranks["Protocolo"].isin(protocolos)
        ]
        df_gini = df_gini[
            df_gini["Mes"].isin(matriz_alvos) & df_gini["Protocolo"].isin(protocolos)
        ]
        df_tempos = df_tempos[
            df_tempos["Mes"].astype(str).str.contains("|".join(matriz_alvos), na=False)
        ]

    if df_ranks.empty:
        log.warning("Nenhum dado disponível para plotar com os filtros atuais.")
        return

    # Converte mês para datetime e deriva colunas auxiliares
    df_gini["Data_Plot"]  = pd.to_datetime(df_gini["Mes"],  format="%Y.%m", errors="coerce")
    df_ranks["Data_Plot"] = pd.to_datetime(df_ranks["Mes"], format="%Y.%m", errors="coerce")
    df_gini["Ano"]  = df_gini["Data_Plot"].dt.strftime("%Y")
    df_ranks["Ano"] = df_ranks["Data_Plot"].dt.strftime("%Y")

    # Reindexação contínua do Gini (preenche lacunas com NaN)
    prots_presentes = df_gini["Protocolo"].dropna().unique()
    idx_completo = pd.MultiIndex.from_product(
        [pd.date_range(df_gini["Data_Plot"].min(), df_gini["Data_Plot"].max(), freq="MS"),
         prots_presentes],
        names=["Data_Plot", "Protocolo"],
    )
    df_gini = (
        df_gini.set_index(["Data_Plot", "Protocolo"])
        .reindex(idx_completo)
        .reset_index()
    )
    df_gini["Ano"] = df_gini["Data_Plot"].dt.strftime("%Y")

    # Enriquecimento de nomes
    dic_nomes = buscar_nomes_empresas(
        df_ranks["ASN"].dropna().unique().tolist(), cfg
    )

    sns.set_theme(style="whitegrid")
    anos_presentes = sorted(df_ranks["Ano"].dropna().unique())

    # ── Bump Charts ───────────────────────────────────────────────────────
    log.info("Gerando Bump Charts...")
    for limite_top in cfg.limites_bump:
        for prot in [p for p in protocolos if p == "IPv6"] or []:
            _plot_bump_chart(df_ranks, prot, limite_top, dic_nomes, cfg)
            for ano in anos_presentes:
                _plot_bump_chart(df_ranks, prot, limite_top, dic_nomes, cfg, ano=ano)

    # ── Gini histórico ────────────────────────────────────────────────────
    log.info("Gerando Índice de Gini histórico...")
    _plot_gini_historico(df_gini, cfg)

    # ── Barras de centralidade mensal ─────────────────────────────────────
    log.info("Gerando gráficos de barras mensais...")
    _plot_barras_centralidade(df_ranks, dic_nomes, cfg)

    # ── Performance computacional ─────────────────────────────────────────
    log.info("Gerando slide de performance computacional...")
    _plot_performance_computacional(df_tempos, cfg)

    # ── Treemaps ──────────────────────────────────────────────────────────
    log.info("Gerando Treemaps de concentração...")
    _plot_treemaps(df_ranks, protocolos, dic_nomes, cfg)

    # ── Gini anual ────────────────────────────────────────────────────────
    log.info("Gerando comparativo anual de Gini...")
    _plot_gini_anual(df_gini, cfg)

    # ── Grafos sintéticos ─────────────────────────────────────────────────
    log.info("Gerando grafos sintéticos do núcleo estratégico...")
    df_hist = df_ranks.groupby(["Protocolo", "ASN"])["Score_Estimado"].mean().reset_index()
    df_anual_agg = (
        df_ranks.dropna(subset=["Ano"])
        .groupby(["Ano", "Protocolo", "ASN"])["Score_Estimado"]
        .mean()
        .reset_index()
    )
    ano_min = str(df_ranks["Ano"].dropna().min())
    ano_max = str(df_ranks["Ano"].dropna().max())

    for prot in protocolos:
        for top_n in [5, 10]:
            df_p = df_hist[df_hist["Protocolo"] == prot]
            if not df_p.empty:
                _plot_grafo_sintetico(
                    df_p, top_n,
                    f"Topologia do Núcleo Histórico ({prot}) — Top {top_n}\n"
                    f"(Média de Centralidade {ano_min}–{ano_max})",
                    f"tcc_08_Grafo_Sintetico_Historico_{prot}_Top{top_n}.png",
                    dic_nomes, cfg,
                )
            for ano in anos_presentes:
                df_pa = df_anual_agg[
                    (df_anual_agg["Protocolo"] == prot) & (df_anual_agg["Ano"] == str(ano))
                ]
                if not df_pa.empty:
                    _plot_grafo_sintetico(
                        df_pa, top_n,
                        f"Topologia do Núcleo Anual ({ano} — {prot}) — Top {top_n}",
                        f"tcc_08_Grafo_Sintetico_Anual_{ano}_{prot}_Top{top_n}.png",
                        dic_nomes, cfg,
                    )


# ===========================================================================
# SEÇÃO 8 — PONTO DE ENTRADA PRINCIPAL
# ===========================================================================

def main() -> None:
    """Orquestrador principal do pipeline BGP."""

    # ── Configuração interativa ───────────────────────────────────────────
    matriz_alvos, protocolos, plotar_historico_global = configurar_pipeline(CFG)

    store = CsvStore(CFG)
    extraidos = store.carregar_extraidos()

    t_inicio_global = time.time()

    # ── Motor 1: Extração e análise por snapshot ──────────────────────────
    for mes in matriz_alvos:
        for prot in protocolos:
            if (mes, prot) in extraidos:
                log.info("[CHECKPOINT] %s (%s) já processado. Pulando.", mes, prot)
                continue
            processar_topologia(mes, prot, CFG, store)

    # ── Motor 2: Geração de painéis analíticos ────────────────────────────
    t_viz_ini = time.time()
    gerar_paineis(matriz_alvos, protocolos, plotar_historico_global, CFG)
    t_viz_fim = time.time()
    store.registrar_tempo("4. Geracao de Paineis", "Todos", "Ambos", t_viz_ini, t_viz_fim)

    t_fim_global = time.time()
    store.registrar_tempo("5. PROJETO INTEIRO", "Todos", "Ambos", t_inicio_global, t_fim_global)

    duracao = t_fim_global - t_inicio_global
    log.info(
        "Pipeline concluído em %dh %dm %ds.",
        int(duracao // 3600),
        int((duracao % 3600) // 60),
        int(duracao % 60),
    )


if __name__ == "__main__":
    main()