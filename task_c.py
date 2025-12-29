from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.vectorstores import FAISS
from dotenv import load_dotenv
load_dotenv()

model=GoogleGenerativeAIEmbeddings( 
    model='models/text-embedding-004'
)

text="""
1.  **Space Exploration:** Space exploration represents humanity's insatiable curiosity and ambition, pushing the boundaries of scientific understanding and technological innovation beyond Earth's confines. Projects like the James Webb Space Telescope reveal breathtaking cosmic vistas, while missions to Mars and the potential for lunar colonization ignite dreams of a multi-planetary future, promising invaluable insights into the origins of life and the universe's vast mysteries, inspiring generations to look upwards and ponder our place within the grand cosmic tapestry.

2.  **Artificial Intelligence:** Artificial intelligence is rapidly transforming nearly every sector of human activity, from healthcare diagnostics and autonomous transportation to financial modeling and personalized entertainment, fundamentally reshaping how we interact with technology and process information. Its increasing sophistication raises complex ethical questions about data privacy, algorithmic bias, job displacement, and the very definition of consciousness, necessitating careful societal deliberation and proactive policy-making to harness its immense potential responsibly while mitigating its inherent risks for a just future.

3.  **Climate Change:** The escalating climate crisis, manifested through increasingly frequent extreme weather events, rising sea levels, and devastating biodiversity loss, poses an existential threat to global ecosystems and human civilization, demanding immediate and coordinated international action. Our planet’s delicate balance is being irrevocably altered by human activities, compelling us to transition towards sustainable energy sources, embrace conservation efforts, and foster a collective commitment to environmental stewardship to preserve the breathtaking natural beauty and life-sustaining resources for future generations.

4.  **The Importance of Literature:** Literature serves as an invaluable mirror to the human condition, offering profound insights into diverse cultures, historical eras, and the intricate complexities of emotion and thought, fostering empathy and critical thinking skills within its readers. Through novels, poetry, and plays, authors weave narratives that transcend time and geography, allowing us to explore alternative perspectives, challenge societal norms, and find solace or inspiration in shared experiences, ultimately enriching our lives and deepening our understanding of what it means to be human in an ever-evolving world.     

5.  **Urban Development:** Modern urban development confronts the significant challenge of creating sustainable, livable, and aesthetically pleasing environments for rapidly growing global populations, balancing infrastructure needs with ecological considerations and community well-being. Architects and city planners are increasingly focusing on incorporating green spaces, public transport networks, and smart technologies to enhance efficiency and resident quality of life, envisioning cities that not only house millions but also foster innovation, cultural exchange, and a strong sense of collective identity amidst the concrete and glass.
"""
splitter=RecursiveCharacterTextSplitter(chunk_size=500,chunk_overlap=50)
docs=splitter.create_documents([text])

vectorstore=FAISS.from_documents(docs,model)
retriver=vectorstore.as_retriever(search_kwargs={'k':1})

result=retriver.invoke('Artificial Intellegence')

answer=[doc.page_content for doc in result]

print(answer)