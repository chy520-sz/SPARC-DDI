"""Positive-list extraction of local drug mechanisms with typed endpoints and provenance."""
import hashlib
import json
import re
from collections import defaultdict

import numpy as np
import pandas as pd
from rdkit import Chem


DB_ID = r'DB\d{5}'
BE_ID = r'BE\d+'
BIO2RDF_DB = 'http://bio2rdf.org/drugbank:'
BIO2RDF_RESOURCE = 'http://bio2rdf.org/drugbank_resource:'
BIO2RDF_VOCAB = 'http://bio2rdf.org/drugbank_vocabulary:'
BIO2RDF_ROLES = {'target': ('Target-Relation', 33), 'enzyme': ('Enzyme-Relation', 53),
                 'transporter': ('Transporter-Relation', 59)}
BIO2RDF_ACTIONS = ('inhibitor', 'substrate', 'inducer')
BIO2RDF_ACTION_REL = 35


def fingerprint(path):
    with path.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    return dict(path=str(path.resolve()), sha256=digest)


def file_inventory(paths):
    return [fingerprint(path) for path in paths]


def bio2rdf(root, *, include_actions=False):
    entity_file, graph_file = root/'entity2id.txt', root/'networks.txt'
    drug_nodes, proteins, associations, ddi_nodes, vocabulary = {}, {}, {}, {}, {}
    with entity_file.open(encoding='utf-8') as source:
        entity_count = int(next(source))
        for line in source:
            name, index = line.rstrip('\n').rsplit('\t', 1)
            name, node = name.strip('<>'), int(index)
            if name.startswith(BIO2RDF_DB):
                value = name.removeprefix(BIO2RDF_DB)
                if re.fullmatch(DB_ID, value):
                    drug_nodes[node] = value
                elif re.fullmatch(BE_ID, value):
                    proteins[node] = value
            elif name.startswith(BIO2RDF_RESOURCE):
                value = name.removeprefix(BIO2RDF_RESOURCE)
                protein_pair = re.fullmatch(f'({DB_ID})_({BE_ID})', value)
                drug_pair = re.fullmatch(f'({DB_ID})_({DB_ID})', value)
                if protein_pair:
                    associations[node] = protein_pair.groups()
                elif drug_pair:
                    ddi_nodes[node] = tuple(sorted(drug_pair.groups()))
            elif name.startswith(BIO2RDF_VOCAB):
                vocabulary[name.removeprefix(BIO2RDF_VOCAB)] = node

    with graph_file.open(encoding='utf-8') as source:
        original_rows = int(next(source))
        edges = np.loadtxt(source, dtype=np.int32, max_rows=original_rows, ndmin=2)
        excluded_trailing_rows = sum(bool(row.strip()) for row in source)
    if edges.shape != (original_rows, 3) or edges[:, :2].min() < 0 or edges[:, :2].max() >= entity_count:
        raise ValueError('Invalid Bio2RDF original triple block')
    relation = edges[:, 2]
    typed = edges[relation == 0, :2]
    drug_reverse = {name: index for index, name in drug_nodes.items()}
    protein_reverse = {name: index for index, name in proteins.items()}
    drug_links = {tuple(row) for row in edges[relation == 34, :2].tolist()}
    catalog = set(drug_nodes.values())
    channels, allowed = {}, {}
    allowed_types = [vocabulary[name] for name, _ in BIO2RDF_ROLES.values()]
    typed_protein_associations = set(typed[np.isin(typed[:, 1], allowed_types), 0].tolist())
    if include_actions:
        action_names = {vocabulary[name]: name for name in BIO2RDF_ACTIONS}
        action_edges = defaultdict(set)
        for association, value in edges[relation == BIO2RDF_ACTION_REL, :2].tolist():
            if value in action_names and association in associations:
                action_edges[association].add(action_names[value])
        roles_by_association = defaultdict(set)
        type_names = {vocabulary[tag]: role for role, (tag, _) in BIO2RDF_ROLES.items()}
        if 'Carrier-Relation' in vocabulary:
            type_names[vocabulary['Carrier-Relation']] = 'carrier'
        for association, type_id in typed[np.isin(typed[:, 1], list(type_names))].tolist():
            roles_by_association[association].add(type_names[type_id])
    for role, (type_name, rel) in BIO2RDF_ROLES.items():
        profiles = defaultdict(set)
        role_actions = {action: defaultdict(set) for action in BIO2RDF_ACTIONS}
        role_edges = {tuple(row) for row in edges[relation == rel, :2].tolist()}
        for association in typed_protein_associations:
            if association not in associations:
                continue
            drug, protein = associations[association]
            db, be = drug_reverse.get(drug), protein_reverse.get(protein)
            if (association, db) not in drug_links or (association, be) not in role_edges or (db, be) not in role_edges:
                continue
            profiles[drug].add(protein)
            if include_actions and roles_by_association[association] == {role}:
                for action in action_edges.get(association, ()):
                    role_actions[action][drug].add(protein)
        allowed[role] = dict(type=type_name, role_relation=rel,
                             same_type_association_rows=int((typed[:, 1] == vocabulary[type_name]).sum()),
                             direct_role_pairs=sum(a in drug_nodes and b in proteins for a, b in role_edges),
                             validated_unique_pairs=sum(map(len, profiles.values())))
        channels[f'bio2rdf_{role}'] = dict(catalog=catalog, profiles=dict(profiles),
                                          semantics=f'DrugBank Bio2RDF R3 typed {role} BE identifiers; '
                                                    'association and direct typed drug-protein links must agree')
        if include_actions:
            channels[f'bio2rdf_{role}']['actions'] = {name: dict(items) for name, items in role_actions.items()}
            allowed[role]['explicit_action_links'] = {name: sum(map(len, items.values()))
                                                       for name, items in role_actions.items()}
    direct_pairs = edges[np.isin(edges[:, 0], list(drug_nodes)) & np.isin(edges[:, 1], list(drug_nodes)), :2]
    raw_pairs = {tuple(sorted((drug_nodes[a], drug_nodes[b]))) for a, b in direct_pairs.tolist()}
    typed_ddi = typed[typed[:, 1] == vocabulary['Drug-Drug-Interaction'], 0]
    ddi_pairs = {ddi_nodes[index] for index in typed_ddi.tolist() if index in ddi_nodes}
    products = {'original_graph_direct_drug_pairs': raw_pairs, 'original_graph_reified_ddi_pairs': ddi_pairs}
    source = dict(files=file_inventory((entity_file, graph_file)), catalog_drugs=len(catalog),
                  snapshot='Bio2RDF DrugBank R3 as distributed with RISE-DDI; upstream generated 2014-07-25. '
                           'Individual annotation dates unavailable.',
                  upstream_release='https://download.bio2rdf.org/files/release/3/release.html',
                  original_triples=original_rows, excluded_trailing_rows=excluded_trailing_rows,
                  positive_list=allowed, multi_role_rule='Require a supported protein-association type and both direct '
                                                        'and reified links of the exact role being counted.',
                  excluded='All DDI records, drug-drug edges, descriptions, and nonlisted roles')
    if include_actions:
        source['explicit_actions'] = dict(relation=BIO2RDF_ACTION_REL, values=list(BIO2RDF_ACTIONS),
                                          rule='The original reified DB–BE association must declare an unambiguous '
                                               'protein role, including when checking for carrier ambiguity, '
                                               'and pass the role-link checks.')
    return channels, source, products


def hetionet(root):
    mappings = [root/name for name in ('node2id.json', 'entity_drug.json')]
    relation_file = root/'relation2id.json'
    paths = [root/'S1_1'/f'{split}_KG.txt' for split in ('train', 'valid', 'test')]
    names, native = {}, set()
    for path in mappings:
        for name, node in json.loads(path.read_text(encoding='utf-8')).items():
            value = name.removeprefix('Compound::')
            if node in names and names[node] != value:
                raise ValueError('Inconsistent Hetionet entity index')
            names[node] = value
            if name.startswith('Compound::') and re.fullmatch(DB_ID, value):
                native.add(value)
    relations = json.loads(relation_file.read_text(encoding='utf-8'))
    edges = np.vstack([np.loadtxt(path, dtype=np.int32, ndmin=2) for path in paths])
    relation = edges[:, 2]
    if set(relation) != set(range(86, 109)) or len(edges) != 1_690_693:
        raise ValueError('Unexpected relation set or shape for the frozen Hetionet graph')
    if (relations['92'], relations['106']) != ('CbG', 'GpPW'):
        raise ValueError('Unexpected binding or pathway relation ID')
    compound_nodes = {node for node, name in names.items() if re.fullmatch(DB_ID, name)}
    seen_nodes = set(np.unique(edges[:, :2]).tolist())
    catalog = native | {names[node] for node in compound_nodes & seen_nodes}
    binding, membership = defaultdict(set), defaultdict(set)
    for compound_node, gene_node in edges[relation == 92, :2].tolist():
        drug, gene = names[compound_node], names[gene_node]
        if compound_node not in compound_nodes or not re.fullmatch(r'Gene::\d+', gene):
            raise ValueError('Hetionet binding requires DrugBank and Entrez Gene endpoints')
        binding[drug].add(gene)
    for gene_node, path_node in edges[relation == 106, :2].tolist():
        gene, pathway = names[gene_node], names[path_node]
        if not re.fullmatch(r'Gene::\d+', gene) or not pathway.startswith('Pathway::'):
            raise ValueError('Hetionet gene-pathway endpoints differ from the allowlist')
        membership[gene].add(pathway)
    pathways = {drug: {path for gene in genes for path in membership.get(gene, ())} for drug, genes in binding.items()}
    pathways = {drug: profile for drug, profile in pathways.items() if profile}
    channels = dict(hetionet_binding=dict(catalog=catalog, profiles=dict(binding),
                                         semantics='Compound binds gene (CbG); binding target, irrespective of action'),
                    hetionet_projected_pathway=dict(catalog=catalog, profiles=pathways,
                                                    semantics='Projection of CbG binding through GpPW gene participation; '
                                                              'not a curated direct drug-pathway link'))
    compound_edge_mask = np.isin(edges[:, 0], list(compound_nodes)) & np.isin(edges[:, 1], list(compound_nodes))
    raw_pairs = {tuple(sorted((names[a], names[b]))) for a, b in edges[compound_edge_mask, :2].tolist()}
    source = dict(files=file_inventory([*mappings, relation_file, *paths]), catalog_drugs=len(catalog),
                  snapshot='Hetionet v1.0-derived processed EmerGNN graph. Individual availability dates unavailable.',
                  triples=len(edges), relations_seen=sorted(set(relations[str(rel)] for rel in np.unique(relation))),
                  positive_list=['CbG', 'GpPW'], catalog_definition='Native compound IDs or observed drug endpoints in the background graph',
                  excluded='All DDI files, compound-to-compound edges, side effects, expression, and all other edge types')
    return channels, source, {'background_direct_drug_pairs': raw_pairs}


def drugbank_example(root):
    drugs = root/'drugs.csv'
    catalog = set(pd.read_csv(drugs, usecols=['drugbank_id']).drugbank_id.dropna())
    channels, paths = {}, [drugs]
    for role in ('target', 'enzyme', 'transporter', 'pathway'):
        path = root/f'drug_{role}s.csv'
        field = f'{role}_id'
        columns = ['drugbank_id', field] if role == 'pathway' else ['drugbank_id', field, 'organism']
        records = pd.read_csv(path, usecols=columns).dropna(subset=['drugbank_id', field])
        if role != 'pathway':
            records = records.loc[records.organism.eq('Humans')]
        if not set(records.drugbank_id) <= catalog:
            raise ValueError('Toy source contains IDs outside the declared illustrative cohort')
        pattern = r'(?:SMP\d+|map\d{5})' if role == 'pathway' else BE_ID
        if not records[field].str.fullmatch(pattern).all():
            raise ValueError(f'Unexpected feature namespace in toy {role} annotations')
        profiles = records.groupby('drugbank_id')[field].agg(set).to_dict()
        channels[f'drugbank_example_{role}'] = dict(catalog=catalog, profiles=profiles,
                                                    semantics=f'ColdDDI public toy DrugBank 5.1.13 {role} IDs, '
                                                              'illustrative sample. Protein associations restricted to Humans.')
        paths.append(path)
    source = dict(files=file_inventory(paths), catalog_drugs=len(catalog),
                  snapshot='ColdDDI public 100-drug illustrative subset of DrugBank 5.1.13 (Jan 2025, per repository)',
                  excluded='DDI records, action text, carriers and nonhuman protein associations. Full licensed release absent.')
    return channels, source


def molecbionet(root, smiles_path, cohort):
    node_file, edge_file = root/'Node_Type.txt', root/'BioKG_DrugBank.txt'
    nodes = pd.read_csv(node_file, sep='\t', dtype={'Node': str, 'Type': str}).set_index('ID', verify_integrity=True)
    chemistry = pd.read_csv(smiles_path, sep='\t', usecols=['ID1', 'ID2', 'X1', 'X2'])
    structures = pd.concat([chemistry[['ID1', 'X1']].set_axis(['drug', 'smiles'], axis=1),
                            chemistry[['ID2', 'X2']].set_axis(['drug', 'smiles'], axis=1)]).drop_duplicates()
    keys_by_drug, drugs_by_key = defaultdict(set), defaultdict(set)
    for drug, smiles in structures.itertuples(index=False, name=None):
        if drug not in cohort:
            continue
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            continue
        key = Chem.MolToInchiKey(molecule)
        if key:
            keys_by_drug[drug].add(key)
            drugs_by_key[key].add(drug)
    graph_keys = nodes.loc[nodes.Type.eq('Drug'), 'Node']
    graph_counts = graph_keys.value_counts()
    mapped = {}
    for index, key in graph_keys.items():
        matches = drugs_by_key.get(key, ())
        if len(matches) == 1 and graph_counts[key] == 1:
            drug = next(iter(matches))
            if len(keys_by_drug[drug]) == 1:
                mapped[index] = drug

    edges = pd.read_csv(edge_file, sep='\t')
    path_rows = edges.loc[edges.Relation.eq('DRUG_PATHWAY_ASSOCIATION')]
    if not (path_rows.Source.eq('Drug') & path_rows.Target.eq('Pathway')).all():
        raise ValueError('Unexpected MolecBioNet pathway relation endpoint types')
    if not (nodes.Type.loc[path_rows['Node 1']].eq('Drug').all()
            and nodes.Type.loc[path_rows['Node 2']].eq('Pathway').all()):
        raise ValueError('MolecBioNet pathway endpoint mapping mismatch')
    profiles = defaultdict(set)
    excluded_drug_development = 0
    for head, tail in path_rows[['Node 1', 'Node 2']].itertuples(index=False, name=None):
        path = nodes.at[tail, 'Node']
        if not re.fullmatch(r'(?:SMP\d+|map\d{5})', path):
            raise ValueError('Unexpected pathway identifier prefix')
        if path.startswith('map07'):
            excluded_drug_development += 1
            continue
        if head in mapped:
            profiles[mapped[head]].add(path)

    ddi = edges.loc[edges.Relation.eq('DDI'), ['Node 1', 'Node 2']]
    raw_pairs = {tuple(sorted((mapped[a], mapped[b]))) for a, b in ddi.itertuples(index=False, name=None)
                 if a in mapped and b in mapped}
    channel = dict(catalog=set(mapped.values()), profiles=dict(profiles),
                   semantics='Direct graph drug-to-pathway links using SMP and KEGG map identifiers; '
                             'map07 drug-development maps excluded and namespaces kept separate')
    source = dict(files=file_inventory((node_file, edge_file, smiles_path)), catalog_drugs=len(mapped),
                  snapshot='MolecBioNet released DrugBank graph; upstream per-edge source snapshots and dates unverified.',
                  upstream_paper='https://doi.org/10.1145/3711896.3737163',
                  mapping='Mutual unique exact full InChIKey between benchmark SMILES and Drug nodes; no name matching',
                  raw_pathway_links=len(path_rows), excluded_drug_development_links=excluded_drug_development,
                  used_pathway_links=sum(map(len, profiles.values())),
                  excluded='DDI rows, all other relations, drug-development maps and ambiguous mappings')
    return channel, source, {'molecbionet_ddi_pairs_with_exact_mapping': raw_pairs}


def load_channels(root, smiles_path, cohort):
    kg, first, first_pairs = bio2rdf(root/'RISE-DDI-main/RISE-DDI-main/data/drugbank')
    het, second, second_pairs = hetionet(root/'EmerGNN-main/EmerGNN-main/DrugBank/data')
    toy, third = drugbank_example(root/'ColdDDI-NeurIPS2026-main/ColdDDI-NeurIPS2026-main/data/public/intermediate/raw')
    pathways, fourth, fourth_pairs = molecbionet(root/'MolecBioNet-main/MolecBioNet-main/data/DrugBank', smiles_path, cohort)
    channels = {**kg, **het, 'molecbionet_direct_pathway': pathways, **toy}
    return channels, dict(bio2rdf=first, hetionet=second, molecbionet=fourth, drugbank_example=third), {
        **first_pairs, **second_pairs, **fourth_pairs}
