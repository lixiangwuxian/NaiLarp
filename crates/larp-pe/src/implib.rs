//! COFF import libraries (`.lib`).
//!
//! An umbrella import library tells us which DLL provides each API that a
//! console title may link against. That is the map the runtime needs to
//! decide which of our implementations answers which import.

use object::read::archive::ArchiveFile;
use object::read::coff::{ImportFile, ImportName, ImportType};

use crate::{ImportSymbol, PeError};

/// One `dll!export` pair described by an import library.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct LibImport {
    pub dll: String,
    pub export: ImportSymbol,
    pub kind: LibImportKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum LibImportKind {
    Code,
    Data,
    Const,
}

/// Result of reading an import library.
#[derive(Debug, Default)]
pub struct ImportLibrary {
    pub imports: Vec<LibImport>,
    /// Members that are not short-format import objects (regular objects,
    /// long-format import descriptors). Reported so nothing is silently lost.
    pub other_members: usize,
}

impl ImportLibrary {
    pub fn parse(data: &[u8]) -> Result<Self, PeError> {
        let archive = ArchiveFile::parse(data)?;
        let mut lib = ImportLibrary::default();
        for member in archive.members() {
            let member = member?;
            match member.data(data) {
                Ok(bytes) => match ImportFile::parse(bytes) {
                    Ok(import) => lib.imports.push(LibImport {
                        dll: String::from_utf8_lossy(import.dll()).into_owned(),
                        export: match import.import() {
                            ImportName::Name(name) => ImportSymbol::Name {
                                hint: 0,
                                name: String::from_utf8_lossy(name).into_owned(),
                            },
                            ImportName::Ordinal(o) => ImportSymbol::Ordinal(o),
                        },
                        kind: match import.import_type() {
                            ImportType::Code => LibImportKind::Code,
                            ImportType::Data => LibImportKind::Data,
                            ImportType::Const => LibImportKind::Const,
                        },
                    }),
                    Err(_) => lib.other_members += 1,
                },
                // A member whose declared size runs past the archive data is
                // malformed, but it must not discard the whole library; count
                // it like any other unreadable member.
                Err(_) => lib.other_members += 1,
            }
        }
        lib.imports.sort();
        lib.imports.dedup();
        Ok(lib)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Standard Unix archive member header: 60 bytes, decimal size at 48..58,
    /// fmag "`\n" at 58..60.
    fn member_header(size: usize) -> [u8; 60] {
        let mut header = [0u8; 60];
        let size_field = format!("{:<10}", size);
        header[48..58].copy_from_slice(size_field.as_bytes());
        header[58] = b'`';
        header[59] = b'\n';
        header
    }

    /// `!<arch>\n` plus one 4-byte junk member that fails `ImportFile::parse`.
    fn junk_archive() -> Vec<u8> {
        let mut data = Vec::new();
        data.extend_from_slice(b"!<arch>\n");
        data.extend_from_slice(&member_header(4));
        data.extend_from_slice(b"junk");
        data
    }

    /// One short-format COFF import member. `flags` packs type and name type.
    fn import_object(symbol: &str, dll: &str, ordinal: u16, flags: u16) -> Vec<u8> {
        let mut data = Vec::new();
        let payload_size = symbol.len() + dll.len() + 2;
        data.extend_from_slice(&0u16.to_le_bytes());
        data.extend_from_slice(&0xffffu16.to_le_bytes());
        data.extend_from_slice(&0u16.to_le_bytes());
        data.extend_from_slice(&0x8664u16.to_le_bytes());
        data.extend_from_slice(&0u32.to_le_bytes());
        data.extend_from_slice(&(payload_size as u32).to_le_bytes());
        data.extend_from_slice(&ordinal.to_le_bytes());
        data.extend_from_slice(&flags.to_le_bytes());
        data.extend_from_slice(symbol.as_bytes());
        data.push(0);
        data.extend_from_slice(dll.as_bytes());
        data.push(0);
        data
    }

    fn archive(members: &[(&str, &[u8])]) -> Vec<u8> {
        let mut data = b"!<arch>\n".to_vec();
        for (name, body) in members {
            let header = data.len();
            data.extend_from_slice(&[b' '; 60]);
            data[header..header + name.len()].copy_from_slice(name.as_bytes());
            data[header + name.len()] = b'/';
            let size = format!("{:<10}", body.len());
            data[header + 48..header + 58].copy_from_slice(size.as_bytes());
            data[header + 58..header + 60].copy_from_slice(b"`\n");
            data.extend_from_slice(body);
            if body.len() % 2 == 1 {
                data.push(b'\n');
            }
        }
        data
    }

    #[test]
    fn oversized_member_is_counted_not_fatal() {
        let mut data = junk_archive();
        data.extend_from_slice(&member_header(0x100));
        // Header declares 256 bytes but only 8 remain in the file.
        data.extend_from_slice(b"12345678");
        let lib =
            ImportLibrary::parse(&data).expect("oversized member must not fail the whole parse");
        assert!(lib.imports.is_empty());
        assert_eq!(lib.other_members, 2);
    }

    #[test]
    fn single_junk_member_unchanged() {
        let lib = ImportLibrary::parse(&junk_archive()).expect("junk member is parseable");
        assert!(lib.imports.is_empty());
        assert_eq!(lib.other_members, 1);
    }

    #[test]
    fn parses_named_and_ordinal_short_import_members() {
        let named = import_object("CreateFileW", "kernel32.dll", 7, 1 << 2);
        let ordinal = import_object("ExitProcess", "user32.dll", 42, 1);
        let data = archive(&[("named.obj", &named), ("ordinal.obj", &ordinal)]);

        let library = ImportLibrary::parse(&data).unwrap();
        assert_eq!(library.other_members, 0);
        assert_eq!(
            library.imports,
            vec![
                LibImport {
                    dll: "kernel32.dll".to_owned(),
                    export: ImportSymbol::Name { hint: 0, name: "CreateFileW".to_owned() },
                    kind: LibImportKind::Code,
                },
                LibImport {
                    dll: "user32.dll".to_owned(),
                    export: ImportSymbol::Ordinal(42),
                    kind: LibImportKind::Data,
                },
            ]
        );
    }

    #[test]
    fn rejects_malformed_archives_and_counts_truncated_members() {
        assert!(matches!(
            ImportLibrary::parse(b"not an archive"),
            Err(PeError::Malformed(_))
        ));
        assert!(matches!(
            ImportLibrary::parse(b"!<arch>\nshort"),
            Err(PeError::Malformed(_))
        ));

        let member = import_object("CreateFileW", "kernel32.dll", 0, 1 << 2);
        let mut truncated = archive(&[("named.obj", &member)]);
        truncated.truncate(truncated.len() - 10);
        let library =
            ImportLibrary::parse(&truncated).expect("a truncated member is counted, not fatal");
        assert!(library.imports.is_empty());
        assert_eq!(library.other_members, 1);

        let library = ImportLibrary::parse(&archive(&[("junk.obj", b"\x01\x02")])).unwrap();
        assert!(library.imports.is_empty());
        assert_eq!(library.other_members, 1);
    }

    #[test]
    fn truncated_trailing_archive_header_is_rejected() {
        let mut data = junk_archive();
        data.push(b'!');

        assert!(ImportLibrary::parse(&data).is_err());
    }

    #[test]
    fn odd_sized_member_padding_keeps_the_next_header_aligned() {
        let mut data = b"!<arch>\n".to_vec();
        data.extend_from_slice(&member_header(3));
        data.extend_from_slice(b"abc\n");
        data.extend_from_slice(&member_header(4));
        data.extend_from_slice(b"junk");

        let lib = ImportLibrary::parse(&data).expect("odd-sized member has one padding byte");
        assert!(lib.imports.is_empty());
        assert_eq!(lib.other_members, 2, "both archive members are visited");
    }
}
