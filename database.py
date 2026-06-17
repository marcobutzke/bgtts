import streamlit as st

@st.cache_data
def leitura_visoes():
    conn = st.connection(name="postgresql", type="sql")
    vendas = conn.query(sql="select * from vendas;", show_spinner=True)
    compras = conn.query(sql="select * from compras;", show_spinner=True)
    producoes = conn.query(sql="select * from producoes;", show_spinner=True)
    consumos = conn.query(sql="select * from consumos;", show_spinner=True)
    pagamentos = conn.query(sql="select * from pagamentos;", show_spinner=True)
    recebimentos = conn.query(sql="select * from recebimentos;", show_spinner=True)
    financeiros = conn.query(sql="select * from financeiros;", show_spinner=True)
    lancamentos = conn.query(sql="select * from lancamentos;", show_spinner=True)
    return vendas, compras, producoes, consumos, pagamentos, recebimentos, financeiros, lancamentos
