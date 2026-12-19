# sistema_recomendacion_arxiv

Sistema de recomendación de papers de arXiv para la asignatura Inteligencia
Computacional en Redes Sociales.

## Qué es

Un recomendador de contenido (content-based) sobre ~3.28M papers de arXiv: dado
lo que el usuario valora positivamente, sugiere papers nuevos con contenido
semánticamente similar. No usa filtrado colaborativo ni datos de otros
usuarios — solo el contenido (título + abstract) de los papers y las
valoraciones propias.

## Cómo funciona (resumen)

1. **Embeddings**: cada paper se codifica como un vector de 1024 dimensiones
   con [SPECTER3](https://huggingface.co/allenai/specter3-base)
   (`allenai/specter3-base`, vía `sentence-transformers`), a partir de
   `"Title: {título}\n\nAbstract: {abstract}"`, normalizado a norma 1.
2. **Índice**: todos los vectores se indexan con FAISS. La similitud se mide
   como producto interno sobre vectores normalizados, es decir, **similitud
   coseno** — de forma consistente en todo el sistema, porque es la métrica
   con la que se entrenó SPECTER3.
3. **Búsqueda semántica**: una consulta en texto libre se codifica igual
   (con un prompt de instrucción específico para queries) y se busca contra
   el índice.
4. **Perfil del usuario y clustering**: en vez de promediar todos los papers
   que te gustan en un único vector de "tus intereses" (lo cual mezclaría
   intereses distintos en uno solo y daría peores resultados), el sistema:
   - reconstruye los embeddings de tus papers valorados con ≥4 estrellas,
   - les aplica **clustering jerárquico aglomerativo** (`scipy.linkage`,
     métrica coseno, enlace promedio) para detectar **grupos de intereses
     distintos** (p. ej. "redes neuronales" y "oceanografía" como dos
     perfiles separados en vez de uno mezclado),
   - calcula un vector de perfil por cada cluster (media ponderada por tu
     valoración),
   - y genera recomendaciones para **cada perfil por separado**, intercalando
     los resultados (round-robin) para que ningún interés grande monopolice
     la lista y todos tus intereses detectados queden representados.
5. **Recomendaciones**: se excluyen todos los papers ya valorados (también
   los valorados bajo, no solo los que alimentan el perfil — si ya lo has
   visto, no debería volver a aparecer).

## Qué hay por dentro

```
config.yaml                  parámetros de datos, preprocesado y búsqueda
src/
  preprocessing/ingest.py    pipeline de ingesta: JSON crudo de arXiv -> embeddings -> índice FAISS + parquet
  embeddings.py              carga de SPECTER3, codificación de papers y de queries
  db.py                      acceso a disco: índice FAISS, metadatos, valoraciones
  engine.py                  lógica de negocio: búsqueda, similares, clustering de perfil, recomendaciones
  components.py              piezas de UI reutilizables (tarjeta de paper, estrellas, etc.)
  cli.py                     comandos `ingest` y `run` (ver pyproject.toml)
app_pages/
  search.py                  página "Buscar" (búsqueda semántica)
  recommendations.py         página "Para ti" (recomendaciones + slider de umbral de clustering)
  rated.py                   página "Mis valoraciones"
streamlit_app.py             punto de entrada de la app, navegación entre páginas
```

El índice FAISS en producción es un `IndexIVFScalarQuantizer` (IVF + SQ8):
agrupa los vectores en celdas (`nlist=2048`) y cuantiza cada componente a 1
byte, de forma que una búsqueda solo recorre un subconjunto de celdas
(`nprobe=64`) en vez de los 3.28M vectores completos — mucho más rápido que
fuerza bruta (de ~260ms a ~8ms por búsqueda) con una pérdida de calidad casi
nula (recall@10 ≈ 0.994 frente al índice exacto). Más detalle en
`OOM_CRASH_INVESTIGATION.md` (no versionado, documento de trabajo local).

## Cómo instalarlo y correrlo en local

Requiere Python ≥3.12.

```bash
git clone https://github.com/Matx1n3/sistema_recomendacion_arxiv
cd sistema_recomendacion_arxiv
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Esto instala las dependencias y dos comandos: `ingest` (pipeline de
preprocesado) y `run` (lanza la app). **Ambos deben ejecutarse desde la raíz
del repo** — leen `config.yaml` y las rutas de `app_pages/` como rutas
relativas al directorio desde el que se invocan.

Después hace falta el índice FAISS y los metadatos en `data/` (ignorados por
git, no viven en el repo). Hay dos formas de conseguirlos:

### Opción A: bajarse los datos ya procesados (recomendado)

Descarga estos dos ficheros y colócalos en `data/` con estos nombres exactos:

- Índice FAISS (`data/papers_ivfsq8.index`, ~3.2GB):
  [descargar](https://upvehueus-my.sharepoint.com/:u:/r/personal/mjimenez089_ikasle_ehu_eus/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Fmjimenez089%5Fikasle%5Fehu%5Feus%2FDocuments%2Fsistema%5Frecomendacion%5Farxiv%2Fpapers%5Fivfsq8%2Eindex&parent=%2Fpersonal%2Fmjimenez089%5Fikasle%5Fehu%5Feus%2FDocuments%2Fsistema%5Frecomendacion%5Farxiv&share=cQoasM8eLbe2RawHoXk9s2ftEgUDxQGfq%2D1uNUwFVcfRqm8d3w)
- Metadatos (`data/papers.parquet`, ~3.8GB):
  [descargar](https://upvehueus-my.sharepoint.com/:u:/r/personal/mjimenez089_ikasle_ehu_eus/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Fmjimenez089%5Fikasle%5Fehu%5Feus%2FDocuments%2Fsistema%5Frecomendacion%5Farxiv%2Fpapers%2Eparquet&parent=%2Fpersonal%2Fmjimenez089%5Fikasle%5Fehu%5Feus%2FDocuments%2Fsistema%5Frecomendacion%5Farxiv&share=cQq%2D3tVovuMqQboWouppZxdZEgUDQ%5Fh%5FB29mUFwKJ%5FNEfu5ZqQ)

### Opción B: generarlos desde cero con `ingest`

Hace falta el [dataset de metadatos de arXiv de Kaggle](https://www.kaggle.com/datasets/Cornell-University/arxiv)
(`arxiv-metadata-oai-snapshot.json`, ~5.7GB) en `data/`, según la ruta
`data.raw_data_path` de `config.yaml`. Luego:

```bash
ingest
```

Lee el JSON línea a línea, calcula embeddings por lotes, construye el índice
FAISS y escribe `data/papers.parquet` y `data/<data.index_path>`. Con el
dataset completo (`max_papers: null` en `config.yaml`) tarda bastante y usa
varios GB de RAM — una GPU acelera mucho la parte de embeddings. Para una
prueba rápida, baja `preprocessing.max_papers` a algo como `5000`.

### Lanzar la app

```bash
run
```

(equivalente a `streamlit run streamlit_app.py`). Abre
[http://localhost:8501](http://localhost:8501).
