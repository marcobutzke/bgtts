import os
from dotenv import load_dotenv
import streamlit as st
from pandasai import Agent
from pandasai.exceptions import PandasAIApiCallError, CodeExecutionError
import pandasai as pai
from pandasai_litellm.litellm import LiteLLM

# Importacao das leitura das bases de dados
from database import leitura_visoes
from resource import visualiza_tabela

# Leitura da chave llm e configuracao do modelo de inteligencia
load_dotenv()
os.environ["OPENAI_API_KEY"]=os.getenv("OPENAI_API_KEY")
llm = LiteLLM(model="gpt-4.1-mini")
pai.config.set({
    "llm": llm
})

# Configuração da visualização da página inicial
st.set_page_config(
    page_title="RAG - Biano Gourmet",
    layout="wide" ,
    page_icon=":material/chat:"
)
st.subheader('Biano Gourmet')
with st.container(horizontal=True):
    st.badge(label='Consulta a base de dados', color='green', icon=':material/table:')
    st.badge(label='Chat & Dash', color='orange', icon=':material/chat:')

# Carga das bases de dados
vendas, compras, producoes, consumos, pagamentos, recebimentos, financeiros, lancamentos = leitura_visoes()
if 'base' not in st.session_state:
    st.session_state['base'] = ''

# Carga da base de dados
with st.popover(label='Escolher Base(s) de Dados', use_container_width=True):
    dfs = ['vendas', 'compras', 'producoes', 'consumos', 'pagamentos', 'recebimentos', 'financeiros', 'lancamentos']
    base = st.segmented_control(label='Escolhas as bases de dados', options=dfs, selection_mode='single')
    if st.button('Carregar os dados'):
        st.session_state['base'] = base
        st.session_state['dataframe'] = eval(base)
# Preparação das bases de dados selecionada e configuração do agent
if st.session_state['base'] != '':
    with st.container(horizontal=True):
        st.badge(label='Base de dados:', color='gray', icon=':material/table:')
        st.badge(label=st.session_state['base'], color='red', icon=':material/list:')
        st.badge(label='Colunas:', color='gray', icon=':material/table:')
        for coluna in st.session_state['dataframe'].columns:
            if coluna in ['ano', 'mes', 'dia'] or str(coluna).startswith('data'):
                st.badge(label=coluna, color='blue', icon=':material/calendar_month:')
            elif (st.session_state['dataframe'][coluna].dtype == 'int64') or \
               (st.session_state['dataframe'][coluna].dtype == 'float64'):
                st.badge(label=coluna, color='yellow', icon=':material/numbers:')
            else:
                st.badge(label=coluna, color='green', icon=':material/text_fields:')
    st.divider()
    agente = Agent(st.session_state['dataframe'])
    pergunta = st.text_input('Pergunte:')
    if st.button('Executar'):
        try:
            resposta = agente.chat(pergunta)
            #st.markdown(resposta.last_code_executed)
            if resposta.type == 'number':
                st.metric(label='Resultado', value=round(resposta.value, 2), border=True, width=200)
            elif resposta.type == 'string':
                st.write(resposta.value)
            elif resposta.type == 'dataframe':
                st.caption('Resultado')
                st.dataframe(resposta.value)
                st.caption('Gráficos')
                visualiza_tabela(resposta.value)
            elif resposta.type == 'chart':
                st.write('Não foi possível gerar o gráfico, retire a referência sobre o gráfico. Todos os gráficos são gerados automativamente a partir de uma tabela.')
            elif resposta.type == 'error':
                st.write('Não foi possível gerar resposta da pergunta.')
        except PandasAIApiCallError:
            print("Atenção: Erro na comunicação com a API de Inteligência Artificial.")
        except CodeExecutionError:
            print("Atenção: A IA gerou uma resposta, mas o formato era inválido ou continha erros.")
        except Exception as e:
            print(f"Ocorreu um erro inesperado: {e}")
