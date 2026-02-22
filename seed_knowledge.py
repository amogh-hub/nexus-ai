#!/usr/bin/env python3
"""
NEXUS AI — Knowledge Seeder
============================
Seeds the knowledge DB with 500+ essential topics so NEXUS
answers common questions on first launch instead of saying
"I don't know" 80% of the time.

Run: python seed_knowledge.py
Or:  python seed_knowledge.py --fast   (100 core topics only)
"""

import sys
import os
import time
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CORE_TOPICS = [
    # Science
    "Physics", "Chemistry", "Biology", "Mathematics", "Astronomy",
    "Quantum mechanics", "Relativity", "Evolution", "DNA", "Genetics",
    "Atom", "Electron", "Proton", "Neutron", "Molecule",
    "Photosynthesis", "Gravity", "Electricity", "Magnetism", "Thermodynamics",
    "Periodic table", "Chemical element", "Carbon", "Hydrogen", "Oxygen",
    "Nitrogen", "Iron", "Gold", "Silver", "Copper",
    "Cell (biology)", "Bacteria", "Virus", "Protein", "Enzyme",
    "Brain", "Heart", "Human body", "Blood", "Immune system",
    "Black hole", "Solar system", "Milky Way", "Star", "Planet",
    "Sun", "Moon", "Mars", "Venus", "Jupiter",
    "Telescope", "Microscope", "Speed of light", "Big Bang", "Universe",

    # Technology
    "Computer", "Internet", "Artificial intelligence", "Machine learning",
    "Algorithm", "Programming", "Software", "Hardware", "Database",
    "Smartphone", "Satellite", "Robot", "Automation", "Cybersecurity",
    "Blockchain", "Cloud computing", "Quantum computing", "Nanotechnology",
    "Semiconductor", "Transistor", "CPU", "GPU", "Memory (computing)",
    "Telephone", "Radio", "Television", "Radar", "Laser",
    "Electricity generation", "Nuclear power", "Solar panel", "Wind turbine",

    # History
    "World War I", "World War II", "French Revolution", "American Revolution",
    "Roman Empire", "Ancient Egypt", "Ancient Greece", "Byzantine Empire",
    "Renaissance", "Industrial Revolution", "Cold War", "Space Race",
    "History of China", "History of India", "Ottoman Empire", "Mongol Empire",
    "Colonialism", "Slavery", "Abolition movement", "Women's suffrage",
    "Civil rights movement", "Holocaust", "Atomic bomb", "United Nations",
    "NATO", "European Union", "Silk Road", "Crusades",

    # Geography
    "United States", "United Kingdom", "China", "India", "Russia",
    "Germany", "France", "Japan", "Brazil", "Australia",
    "Canada", "Mexico", "Pakistan", "Nigeria", "South Africa",
    "Egypt", "Saudi Arabia", "Turkey", "Indonesia", "Argentina",
    "Africa", "Asia", "Europe", "North America", "South America",
    "Antarctica", "Pacific Ocean", "Atlantic Ocean", "Indian Ocean",
    "Amazon River", "Nile River", "Mount Everest", "Sahara Desert",
    "Amazon rainforest", "Himalayas", "Alps", "Rocky Mountains",
    "London", "Paris", "New York City", "Tokyo", "Beijing",
    "Mumbai", "Moscow", "Berlin", "Sydney", "Cairo",

    # Famous People (scientists, leaders, artists)
    "Albert Einstein", "Isaac Newton", "Charles Darwin", "Marie Curie",
    "Nikola Tesla", "Stephen Hawking", "Richard Feynman", "Carl Sagan",
    "Leonardo da Vinci", "Galileo Galilei", "Aristotle", "Plato",
    "Socrates", "Archimedes", "Pythagoras", "Euclid", "Copernicus",
    "William Shakespeare", "Wolfgang Amadeus Mozart", "Ludwig van Beethoven",
    "Pablo Picasso", "Vincent van Gogh", "Michelangelo", "Rembrandt",
    "Abraham Lincoln", "George Washington", "Napoleon Bonaparte",
    "Julius Caesar", "Cleopatra", "Alexander the Great", "Genghis Khan",
    "Mahatma Gandhi", "Nelson Mandela", "Martin Luther King Jr",
    "Adolf Hitler", "Joseph Stalin", "Winston Churchill", "Franklin D. Roosevelt",

    # Philosophy & Culture
    "Philosophy", "Ethics", "Logic", "Metaphysics", "Epistemology",
    "Religion", "Christianity", "Islam", "Buddhism", "Hinduism",
    "Judaism", "Atheism", "Democracy", "Communism", "Capitalism",
    "Socialism", "Fascism", "Human rights", "Freedom of speech",

    # Arts & Literature
    "Literature", "Poetry", "Music", "Painting", "Sculpture",
    "Architecture", "Film", "Theater", "Dance", "Photography",
    "Homer (author)", "Dante Alighieri", "Geoffrey Chaucer",
    "Jane Austen", "Charles Dickens", "Mark Twain", "Leo Tolstoy",

    # Medicine & Health
    "Medicine", "Disease", "Cancer", "Diabetes", "Heart disease",
    "Vaccination", "Antibiotic", "Surgery", "Mental health",
    "Nutrition", "Exercise", "Sleep", "Stress", "Depression",
    "Pandemic", "COVID-19", "Influenza", "Malaria", "Tuberculosis",

    # Economy & Society
    "Economics", "Gross domestic product", "Inflation", "Stock market",
    "Trade", "Globalization", "Poverty", "Education", "Language",
    "Culture", "Society", "Psychology", "Sociology", "Anthropology",

    # Nature & Environment
    "Climate change", "Global warming", "Greenhouse gas", "Deforestation",
    "Biodiversity", "Ecosystem", "Food chain", "Ocean", "Coral reef",
    "Rainforest", "Endangered species", "Extinction", "Recycling",
    "Renewable energy", "Fossil fuel", "Pollution", "Water cycle",
    "Earthquake", "Volcano", "Tsunami", "Hurricane", "Tornado",

    # Concepts
    "Time", "Space", "Energy", "Force", "Wave", "Frequency",
    "Pressure", "Temperature", "Mass", "Speed", "Acceleration",
    "Momentum", "Light", "Sound", "Heat", "Entropy",
    "Democracy", "Sovereignty", "Law", "Justice", "Government",
    "Photon", "Neutrino", "Quark", "Antimatter", "Dark matter",
]

EXTENDED_TOPICS = [
    # Extra tech
    "Python (programming language)", "Linux", "Open source",
    "Encryption", "Wi-Fi", "GPS", "USB", "HTML", "JavaScript",
    "Data science", "Neural network", "Deep learning", "Computer vision",
    "Natural language processing", "Virtual reality", "Augmented reality",

    # Extra science
    "String theory", "Multiverse", "CRISPR", "Stem cell", "Cloning",
    "Neuroscience", "Consciousness", "Cognitive science", "Behavioral economics",
    "Game theory", "Chaos theory", "Fractal", "Prime number",

    # Extra history
    "Ancient Rome", "Ancient China", "Aztec Empire", "Inca Empire",
    "Viking Age", "Middle Ages", "Age of Exploration", "Scientific Revolution",
    "American Civil War", "French Revolution", "Russian Revolution",
    "Korean War", "Vietnam War", "Gulf War", "Iraq War",

    # Extra geography
    "Mediterranean Sea", "Arctic Ocean", "Caribbean Sea", "Persian Gulf",
    "Scandinavia", "Balkans", "Middle East", "Southeast Asia", "Sub-Saharan Africa",
    "North Africa", "Central America", "Polynesia",
    "Italy", "Spain", "Netherlands", "Poland", "Ukraine",
    "Iran", "Iraq", "Syria", "Afghanistan", "North Korea", "South Korea",
    "Vietnam", "Thailand", "Malaysia", "Bangladesh", "Ethiopia", "Kenya",

    # Extra people
    "Elon Musk", "Steve Jobs", "Bill Gates", "Jeff Bezos", "Mark Zuckerberg",
    "Warren Buffett", "Alan Turing", "Tim Berners-Lee", "Linus Torvalds",
    "Sigmund Freud", "Carl Jung", "Jean Piaget", "B. F. Skinner",
    "Karl Marx", "Friedrich Nietzsche", "Immanuel Kant", "René Descartes",
    "John Locke", "David Hume", "Voltaire", "Jean-Paul Sartre",
    "Tupac Amaru II", "Simón Bolívar", "Che Guevara", "Fidel Castro",
    "Mao Zedong", "Ho Chi Minh", "Jawaharlal Nehru", "Sun Yat-sen",

    # Extra culture
    "Mythology", "Greek mythology", "Norse mythology", "Egyptian mythology",
    "Folklore", "Fairy tale", "Martial arts", "Chess", "Olympic Games",
    "Football (soccer)", "Basketball", "Cricket", "Tennis", "Baseball",
]


def run_seed(fast=False, delay=1.0):
    print("\n" + "=" * 60)
    print("  🌱 NEXUS AI — Knowledge Seeder")
    print("=" * 60)

    from core.engine import NexusEngine
    engine = NexusEngine()
    print("\n[1/3] Initializing NEXUS engine...")
    if not engine.initialize():
        print("❌ Engine failed to initialize")
        return False

    topics = CORE_TOPICS if fast else CORE_TOPICS + EXTENDED_TOPICS
    total = len(topics)

    print(f"[2/3] Seeding {total} topics ({'fast mode' if fast else 'full mode'})...")
    print(f"      Estimated time: ~{int(total * delay / 60)} minutes\n")

    learned = 0
    skipped = 0
    failed = 0

    for i, topic in enumerate(topics, 1):
        # Check if already known
        knowledge = engine.knowledge_graph.get_knowledge(topic)
        if knowledge.get('found') and knowledge.get('related_count', 0) > 3:
            skipped += 1
            if i % 25 == 0:
                print(f"  [{i}/{total}] ... {skipped} skipped, {learned} learned, {failed} failed")
            continue

        try:
            result = engine.trainer.learn_topic(topic)
            if result.get('status') == 'learned':
                facts = result.get('facts_added', 0)
                print(f"  ✅ [{i}/{total}] {topic} ({facts} facts)")
                learned += 1
            else:
                print(f"  ⚠️  [{i}/{total}] {topic} — not found on Wikipedia")
                failed += 1
        except Exception as e:
            print(f"  ❌ [{i}/{total}] {topic} — error: {e}")
            failed += 1

        time.sleep(delay)  # Respect Wikipedia rate limits

    print(f"\n[3/3] Seeding complete!")
    print(f"  ✅ Learned:  {learned}")
    print(f"  ⏩ Skipped:  {skipped} (already known)")
    print(f"  ❌ Failed:   {failed}")
    print(f"  📚 Total topics in DB: {learned + skipped}")

    engine.shutdown()
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NEXUS AI Knowledge Seeder")
    parser.add_argument("--fast", action="store_true", help="Seed core 250 topics only (~4 min)")
    parser.add_argument("--delay", type=float, default=1.0, help="Delay between requests (default: 1.0s)")
    args = parser.parse_args()

    run_seed(fast=args.fast, delay=args.delay)
