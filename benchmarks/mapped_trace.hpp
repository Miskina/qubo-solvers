#pragma once
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <bit>
#include <core.hpp>
#include <cstring>

namespace annealer::experiment
{
// A native benchmark logger using the same standard .npy representation.
class MappedTrace
{
   public:
    MappedTrace(const std::string& path, size_t rows, size_t columns)
    {
        QS_ASSERT(std::endian::native == std::endian::little,
                        "Benchmark requires little endian");
        std::string header =
            "{'descr': '<f8', 'fortran_order': False, 'shape': (" +
            std::to_string(rows) + ", " + std::to_string(columns) + "), }";
        header.append((64 - (10 + header.size() + 1) % 64) % 64, ' ');
        header += '\n';
        QS_ASSERT(header.size() < 65536, "NPY header too long");
        m_header_bytes = header.size() + 10;
        const size_t data_bytes =
            checked_product(checked_product(rows, columns), sizeof(double));
        QS_ASSERT(data_bytes <= SIZE_MAX - m_header_bytes,
                        "NPY size overflow");
        m_bytes = m_header_bytes + data_bytes;
        QS_ASSERT(m_bytes <= INT64_MAX,
                        "Trace exceeds file offset range");
        m_fd = open(path.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
        QS_ASSERT(m_fd >= 0 && ftruncate(m_fd, off_t(m_bytes)) == 0,
                        "Cannot create trace mapping");
        unsigned char prefix[10] = {
            0x93,
            'N',
            'U',
            'M',
            'P',
            'Y',
            1,
            0,
            static_cast<unsigned char>(header.size() & 255),
            static_cast<unsigned char>(header.size() >> 8)};
        m_mapping =
            mmap(nullptr, m_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, m_fd, 0);
        QS_ASSERT(m_mapping != MAP_FAILED, "Cannot map trace");
        std::memcpy(m_mapping, prefix, sizeof(prefix));
        std::memcpy(static_cast<char*>(m_mapping) + 10, header.data(),
                    header.size());
    }

    MappedTrace(const MappedTrace&) = delete;

    ~MappedTrace()
    {
        QS_ASSERT(munmap(m_mapping, m_bytes) == 0 && close(m_fd) == 0,
                        "Cannot close trace mapping");
    }

    double* data() noexcept
    {
        return reinterpret_cast<double*>(static_cast<char*>(m_mapping) +
                                         m_header_bytes);
    }

    void flush() const
    {
        QS_ASSERT(msync(m_mapping, m_bytes, MS_SYNC) == 0,
                        "Cannot flush trace");
    }

   private:
    int    m_fd;
    void*  m_mapping;
    size_t m_bytes;
    size_t m_header_bytes;
};
}  // namespace annealer::experiment
