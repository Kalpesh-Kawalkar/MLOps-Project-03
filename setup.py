from setuptools import find_packages, setup


setup(
    name="textsummarizer",
    version="0.0.1",
    description="An end-to-end text summarization project using Hugging Face Transformers and FastAPI.",
    author="Kalpesh Kawalkar",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    include_package_data=True,
)
