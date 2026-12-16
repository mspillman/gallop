import os
import time
os.system("pkill -f streamlit")
time.sleep(1)
# comment gallop/gallop_streamlit.py
os.system("streamlit run gallop/gallop_streamlit.py")
