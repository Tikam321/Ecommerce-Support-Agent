import streamlit as st
from agent.agent import build_agent

st.set_page_config(page_title="HR Assistant", page_icon="🤖")
st.title("HR Policy Assistant")

if "agent" not in st.session_state:
    st.session_state.agent = build_agent()
    st.session_state.messages = []

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

if prompt := st.chat_input("Ask Customer Support Agent.."):
    st.chat_message("user").write(prompt)
    response = st.session_state.agent.run(prompt)
    st.chat_message("assistant").write(response)
    with st.expander("Debug: Memory"):
        mem = st.session_state.agent.memory
        st.write(f"**k={mem.k}**")
        st.write(f"Stored in chat_memory: {len(mem.chat_memory.messages)} msgs")
        st.write(f"Passed to LLM (buffer): {len(mem.buffer)} msgs")
        for msg in mem.buffer:
            st.write(f"- **{msg.type}:** {msg.content[:200]}")
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.messages.append({"role": "assistant", "content": response})
